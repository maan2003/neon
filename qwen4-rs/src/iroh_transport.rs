//! Embedded post-quantum iroh transport + `rho-iroh-auth` for `qwen4-rs`.
//!
//! Runs directly inside `qwen4-rs` using `rho`'s vendored post-quantum `iroh`
//! (ML-DSA-65 + X25519MLKEM768 + TLS 1.3), `iroh-ipc-transport` for local
//! same-user control, and `rho-iroh-auth` (`IrohAuth` backed by `RhoDb`,
//! `PairingLink`, Crockford `EnrollmentCode`, and live revocation).
//!
//! Serves two ALPNs on the same PQ iroh endpoint:
//! - `rho/local-inference/1`: OpenAI `/v1/chat/completions` streams handed
//!   straight into `qwen4-rs`'s HTTP/SSE handler via in-process `UnixStream::pair()`.
//! - `rho/local-ctl/1`: control plane (`id`, `pair`, `approve <CODE>`,
//!   `revoke <ID>`, `clients`) reachable locally via `iroh-ipc-transport`
//!   (same-user preapproved) AND remotely by any already-approved client.

use std::os::unix::fs::PermissionsExt as _;
use std::os::unix::net::UnixStream as StdUnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use iroh::{Endpoint, EndpointAddr, EndpointId, RelayId, SecretKey};
use redb::TableDefinition;
use rho_db::RhoDb;
use rho_iroh_auth::{
    ClientAuthResult, EnrollmentCode, IrohAuth, PairingLink, ServerAuthDecision,
};
use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::net::UnixStream;
use tokio::sync::watch;

/// ALPN for OpenAI `/v1/chat/completions` inference streams over PQ iroh.
pub const ALPN: &[u8] = b"rho/local-inference/1";

/// ALPN for local (`iroh-ipc-transport`) and remote (`rho-iroh-auth`) control.
pub const CTL_ALPN: &[u8] = b"rho/local-ctl/1";

const SERVER_SECRET: TableDefinition<(), &[u8; 32]> =
    TableDefinition::new("neon_iroh_pq_secret_v1");

/// Installs the TLS 1.3 post-quantum CryptoProvider matching `rho`.
pub fn ensure_crypto_provider() {
    if rustls::crypto::CryptoProvider::get_default().is_none() {
        let mut provider = rustls::crypto::aws_lc_rs::default_provider();
        provider.kx_groups = vec![
            rustls::crypto::aws_lc_rs::kx_group::X25519MLKEM768,
            rustls::crypto::aws_lc_rs::kx_group::SECP384R1,
            rustls::crypto::aws_lc_rs::kx_group::X25519,
            rustls::crypto::aws_lc_rs::kx_group::SECP256R1,
        ];
        provider.cipher_suites = vec![
            rustls::crypto::aws_lc_rs::cipher_suite::TLS13_AES_256_GCM_SHA384,
            rustls::crypto::aws_lc_rs::cipher_suite::TLS13_AES_128_GCM_SHA256,
            rustls::crypto::aws_lc_rs::cipher_suite::TLS13_CHACHA20_POLY1305_SHA256,
        ];
        let _ = provider.install_default();
    }
}

/// Default persistent state directory (`~/.local/state/neon`).
pub fn default_state_dir() -> Result<PathBuf, String> {
    if let Ok(xdg) = std::env::var("XDG_STATE_HOME") {
        if !xdg.trim().is_empty() {
            return Ok(PathBuf::from(xdg).join("neon"));
        }
    }
    let home = std::env::var("HOME").map_err(|_| "HOME is not set".to_string())?;
    Ok(PathBuf::from(home).join(".local").join("state").join("neon"))
}

fn db_path(state_dir: &Path) -> PathBuf {
    state_dir.join("iroh.redb")
}

fn ipc_dir(state_dir: &Path) -> PathBuf {
    state_dir.join("ipc")
}

fn client_ipc_dir(state_dir: &Path) -> PathBuf {
    state_dir.join("client-ipc")
}

fn endpoint_file(state_dir: &Path) -> PathBuf {
    state_dir.join("endpoint")
}

fn create_private_dir(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("create state dir {}: {}", dir.display(), e))?;
    let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    Ok(())
}

async fn load_or_create_secret(db: &RhoDb) -> SecretKey {
    let mut write = db.write().await;
    let mut table = write.open_table(SERVER_SECRET);
    if let Some(existing) = table.get(()) {
        let bytes = *existing.value();
        return SecretKey::from_bytes(&bytes);
    }
    let secret = SecretKey::generate();
    let bytes = secret.to_bytes();
    table.insert((), &bytes);
    drop(table);
    write.commit();
    secret
}

pub fn format_endpoint_spec(secret: &SecretKey) -> String {
    format!(
        "{}.{}",
        secret.public().to_z32(),
        secret.derive_routing_key().public().to_z32()
    )
}

/// Handle to the running embedded PQ-iroh listener inside `qwen4-rs`.
pub struct IrohHandle {
    pub endpoint_spec: String,
    shutdown_tx: watch::Sender<bool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl IrohHandle {
    pub fn shutdown(mut self) {
        let _ = self.shutdown_tx.send(true);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for IrohHandle {
    fn drop(&mut self) {
        let _ = self.shutdown_tx.send(true);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

/// Starts the embedded PQ-iroh + `rho-iroh-auth` + `iroh-ipc-transport`
/// listener on a dedicated Tokio runtime inside `qwen4-rs`.
pub fn spawn_iroh_server<F>(state_dir: PathBuf, on_stream: F) -> Result<IrohHandle, String>
where
    F: Fn(StdUnixStream) + Send + Sync + 'static,
{
    ensure_crypto_provider();
    create_private_dir(&state_dir)?;
    let on_stream = Arc::new(on_stream);
    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<String, String>>();

    let thread = std::thread::Builder::new()
        .name("neon-iroh".to_string())
        .spawn(move || {
            let rt = match tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("tokio runtime: {}", e)));
                    return;
                }
            };
            rt.block_on(async move {
                let db = RhoDb::open(db_path(&state_dir));
                let secret = load_or_create_secret(&db).await;
                let spec = format_endpoint_spec(&secret);
                let routing_id = secret.derive_routing_key().public();
                let auth = IrohAuth::new(db, secret.public());

                let ipc_path = ipc_dir(&state_dir);
                if let Err(e) = create_private_dir(&ipc_path) {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
                let discovery = iroh_ipc_transport::LocalDiscovery::new(&ipc_path);
                let _ = discovery.sweep().await;
                let ipc = match iroh_ipc_transport::IpcTransport::prepare(discovery, secret.public()).await {
                    Ok(t) => Arc::new(t),
                    Err(e) => {
                        let _ = ready_tx.send(Err(format!("bind iroh-ipc-transport: {:#}", e)));
                        return;
                    }
                };

                let endpoint = match Endpoint::builder(iroh::endpoint::presets::N0)
                    .secret_key(secret)
                    .alpns(vec![ALPN.to_vec(), CTL_ALPN.to_vec()])
                    .add_custom_transport(ipc.clone())
                    .path_selector(Arc::new(iroh_ipc_transport::PreferIpcTransport))
                    .bind()
                    .await
                {
                    Ok(ep) => ep,
                    Err(e) => {
                        let _ = ipc.close().await;
                        let _ = ready_tx.send(Err(format!("bind iroh endpoint: {:#}", e)));
                        return;
                    }
                };

                let _ = std::fs::write(endpoint_file(&state_dir), format!("{}\n", endpoint.id().to_z32()));
                let _ = tokio::time::timeout(Duration::from_secs(10), endpoint.online()).await;

                eprintln!("[qwen4-rs iroh] endpoint: {}", spec);
                eprintln!("[qwen4-rs iroh] state db: {}", db_path(&state_dir).display());
                let _ = ready_tx.send(Ok(spec.clone()));

                loop {
                    tokio::select! {
                        biased;
                        _ = shutdown_rx.changed() => {
                            if *shutdown_rx.borrow() {
                                break;
                            }
                        }
                        incoming = endpoint.accept() => {
                            let Some(incoming) = incoming else { break };
                            let auth = auth.clone();
                            let on_stream = Arc::clone(&on_stream);
                            let spec = spec.clone();
                            let ep_id = endpoint.id();
                            tokio::spawn(async move {
                                handle_incoming_connection(
                                    incoming, auth, ep_id, routing_id, spec, on_stream,
                                )
                                .await;
                            });
                        }
                    }
                }

                endpoint.close().await;
                let _ = ipc.close().await;
            });
        })
        .map_err(|e| format!("spawn neon-iroh thread: {}", e))?;

    let endpoint_spec = ready_rx
        .recv()
        .map_err(|_| "neon-iroh thread exited before ready".to_string())??;
    Ok(IrohHandle {
        endpoint_spec,
        shutdown_tx,
        thread: Some(thread),
    })
}

async fn handle_incoming_connection<F>(
    incoming: iroh::endpoint::Incoming,
    auth: IrohAuth,
    server_endpoint_id: EndpointId,
    routing_id: RelayId,
    spec: String,
    on_stream: Arc<F>,
) where
    F: Fn(StdUnixStream) + Send + Sync + 'static,
{
    // Local same-user callers arrive via iroh-ipc-transport and are trusted
    // in memory automatically (same model as rho-agent-host).
    let local = matches!(
        incoming.remote_addr(),
        iroh::endpoint::IncomingAddr::Custom(addr)
            if addr.id() == iroh_ipc_transport::IPC_TRANSPORT_ID
    );
    let conn = match incoming.await {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[qwen4-rs iroh] handshake failed: {:#}", e);
            return;
        }
    };
    let client_id = conn.remote_id();
    if local {
        auth.trust_in_memory(client_id).await;
    }
    let preapproved = auth.preapprove_endpoint(client_id).await;
    match rho_iroh_auth::authenticate_server_connection(&auth, &conn, preapproved).await {
        Ok(ServerAuthDecision::Approved) => {
            if !local {
                eprintln!(
                    "[qwen4-rs iroh] authenticated client {} (alpn={})",
                    client_id.to_z32(),
                    String::from_utf8_lossy(conn.alpn())
                );
            }
        }
        Ok(ServerAuthDecision::EnrollmentRequired(code)) => {
            eprintln!(
                "[qwen4-rs iroh] enrollment code {} for client {} — approve with:\n  qwen4-rs --iroh-approve {}",
                code,
                client_id.to_z32(),
                code
            );
            conn.close(0u32.into(), b"iroh authentication required");
            return;
        }
        Ok(ServerAuthDecision::Unavailable) => {
            eprintln!(
                "[qwen4-rs iroh] enrollment queue full for client {}",
                client_id.to_z32()
            );
            conn.close(0u32.into(), b"iroh authentication required");
            return;
        }
        Err(e) => {
            eprintln!(
                "[qwen4-rs iroh] auth failed for {}: {:#}",
                client_id.to_z32(),
                e
            );
            conn.close(0u32.into(), b"iroh authentication failed");
            return;
        }
    }

    if conn.alpn() == CTL_ALPN {
        serve_control_connection(conn, &auth, server_endpoint_id, routing_id, &spec).await;
        return;
    }

    if conn.alpn() != ALPN {
        conn.close(0u32.into(), b"unknown alpn");
        return;
    }

    loop {
        let (q_send, q_recv) = match conn.accept_bi().await {
            Ok(pair) => pair,
            Err(_) => break,
        };
        let on_stream = Arc::clone(&on_stream);
        tokio::spawn(async move {
            if let Err(e) = bridge_bi_stream(q_send, q_recv, on_stream).await {
                eprintln!("[qwen4-rs iroh] stream error: {}", e);
            }
        });
    }
}

async fn serve_control_connection(
    conn: iroh::endpoint::Connection,
    auth: &IrohAuth,
    endpoint_id: EndpointId,
    routing_id: RelayId,
    spec: &str,
) {
    while let Ok((mut send, recv)) = conn.accept_bi().await {
        let mut reader = BufReader::new(recv);
        let mut line = String::new();
        if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
            break;
        }
        let reply =
            handle_control_command(line.trim(), auth, endpoint_id, routing_id, spec).await;
        let _ = send.write_all(reply.as_bytes()).await;
        let _ = send.finish();
        let _ = send.stopped().await;
    }
}

async fn bridge_bi_stream<F>(
    mut q_send: iroh::endpoint::SendStream,
    mut q_recv: iroh::endpoint::RecvStream,
    on_stream: Arc<F>,
) -> Result<(), String>
where
    F: Fn(StdUnixStream) + Send + Sync + 'static,
{
    let (local_std, handler_std) =
        StdUnixStream::pair().map_err(|e| format!("unix socketpair: {}", e))?;
    local_std
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking: {}", e))?;
    let local_async =
        UnixStream::from_std(local_std).map_err(|e| format!("tokio UnixStream: {}", e))?;

    std::thread::spawn(move || on_stream(handler_std));

    let (mut u_read, mut u_write) = local_async.into_split();

    let client_to_handler = async {
        tokio::io::copy(&mut q_recv, &mut u_write).await?;
        let _ = u_write.flush().await;
        std::future::pending::<std::io::Result<()>>().await
    };
    let handler_to_client = async {
        tokio::io::copy(&mut u_read, &mut q_send).await?;
        let _ = q_send.finish();
        let _ = q_send.stopped().await;
        Ok::<(), std::io::Error>(())
    };

    tokio::select! {
        r1 = client_to_handler => {
            let _ = q_send.reset(0u32.into());
            r1.map_err(|e| e.to_string())
        }
        r2 = handler_to_client => {
            r2.map_err(|e| e.to_string())
        }
    }
}

async fn handle_control_command(
    cmd: &str,
    auth: &IrohAuth,
    endpoint_id: EndpointId,
    routing_id: RelayId,
    spec: &str,
) -> String {
    let mut parts = cmd.split_whitespace();
    match parts.next() {
        Some("id") => format!("OK {}\n", spec),
        Some("pair") => {
            let key = auth.mint_pairing_key().await;
            let link = PairingLink {
                endpoint_id,
                routing_id: Some(routing_id),
                key,
            };
            format!("OK {}\n", link)
        }
        Some("approve") => {
            let Some(code_str) = parts.next() else {
                return "ERR usage: approve <enrollment-code>\n".to_string();
            };
            let code: EnrollmentCode = match code_str.parse() {
                Ok(c) => c,
                Err(e) => return format!("ERR invalid enrollment code `{}`: {}\n", code_str, e),
            };
            match auth.approve_code(&code).await {
                Ok(client_id) => format!("OK approved {}\n", client_id.to_z32()),
                Err(_) => format!("ERR unknown or expired enrollment code `{}`\n", code),
            }
        }
        Some("revoke") => {
            let Some(id_str) = parts.next() else {
                return "ERR usage: revoke <endpoint-id>\n".to_string();
            };
            let id = match EndpointId::from_z32(id_str) {
                Ok(id) => id,
                Err(e) => return format!("ERR invalid endpoint id `{}`: {}\n", id_str, e),
            };
            if auth.revoke(id).await {
                format!("OK revoked {}\n", id.to_z32())
            } else {
                format!("OK not-found {}\n", id.to_z32())
            }
        }
        Some("clients") => {
            let clients = auth.trusted_clients().await;
            if clients.is_empty() {
                "OK (no trusted clients)\n".to_string()
            } else {
                let mut out = String::from("OK\n");
                for c in clients {
                    if let Some(name) = c.name {
                        out.push_str(&format!(
                            "{}  trusted_at={}  {}\n",
                            c.endpoint_id.to_z32(),
                            c.trusted_at_unix_secs,
                            name
                        ));
                    } else {
                        out.push_str(&format!(
                            "{}  trusted_at={}\n",
                            c.endpoint_id.to_z32(),
                            c.trusted_at_unix_secs
                        ));
                    }
                }
                out
            }
        }
        _ => format!("ERR unknown control command `{}`\n", cmd),
    }
}

/// Dials the local running `qwen4-rs` over `iroh-ipc-transport` on `CTL_ALPN`
/// (same-user preapproved via `rho-iroh-auth`) and runs one control command.
async fn send_local_iroh_control(state_dir: &Path, command: &str) -> Result<String, String> {
    ensure_crypto_provider();
    let ep_text = std::fs::read_to_string(endpoint_file(state_dir)).map_err(|e| {
        format!(
            "cannot read {} ({}); is `qwen4-rs --serve ... --iroh` running?",
            endpoint_file(state_dir).display(),
            e
        )
    })?;
    let host_id = EndpointId::from_z32(ep_text.trim())
        .map_err(|e| format!("invalid endpoint id in {}: {}", endpoint_file(state_dir).display(), e))?;

    let discovery = iroh_ipc_transport::LocalDiscovery::new(ipc_dir(state_dir));
    let addr = discovery
        .resolve(host_id)
        .await
        .map_err(|e| format!("resolve local neon ipc: {:#}", e))?
        .ok_or_else(|| {
            format!(
                "no running `qwen4-rs --iroh` found in {}",
                ipc_dir(state_dir).display()
            )
        })?;
    let target = EndpointAddr::from_parts(host_id, [addr]);

    let cdir = client_ipc_dir(state_dir);
    create_private_dir(&cdir)?;
    let cdisc = iroh_ipc_transport::LocalDiscovery::new(&cdir);
    let _ = cdisc.sweep().await;
    let secret = SecretKey::generate();
    let cipc = Arc::new(
        iroh_ipc_transport::IpcTransport::prepare(cdisc, secret.public())
            .await
            .map_err(|e| format!("prepare client ipc: {:#}", e))?,
    );
    let endpoint = Endpoint::builder(iroh::endpoint::presets::N0DisableRelay)
        .secret_key(secret)
        .add_custom_transport(cipc.clone())
        .path_selector(Arc::new(iroh_ipc_transport::PreferIpcTransport))
        .bind()
        .await
        .map_err(|e| format!("bind client iroh endpoint: {:#}", e))?;

    let res = tokio::time::timeout(Duration::from_secs(10), async {
        let conn = endpoint
            .connect(target, CTL_ALPN)
            .await
            .map_err(|e| format!("connect local neon over iroh-ipc: {:#}", e))?;
        let decision = rho_iroh_auth::authenticate_client(&conn, endpoint.id(), None)
            .await
            .map_err(|e| format!("authenticate local control: {:#}", e))?;
        if decision != ClientAuthResult::Approved {
            return Err(format!("local control not approved: {:?}", decision));
        }
        let (mut send, mut recv) = conn
            .open_bi()
            .await
            .map_err(|e| format!("open control stream: {}", e))?;
        send.write_all(format!("{}\n", command).as_bytes())
            .await
            .map_err(|e| format!("write control command: {}", e))?;
        send.finish().map_err(|e| format!("finish control write: {}", e))?;
        let raw = recv
            .read_to_end(64 * 1024)
            .await
            .map_err(|e| format!("read control reply: {}", e))?;
        parse_control_reply(&String::from_utf8_lossy(&raw))
    })
    .await
    .map_err(|_| "local iroh control timed out".to_string())?;

    endpoint.close().await;
    let _ = cipc.close().await;
    res
}

fn parse_control_reply(text: &str) -> Result<String, String> {
    let mut lines = text.lines();
    let first = lines.next().unwrap_or("");
    if let Some(err) = first.strip_prefix("ERR ") {
        return Err(err.to_string());
    }
    if let Some(rest) = first.strip_prefix("OK ") {
        return Ok(rest.to_string());
    }
    if first == "OK" {
        let rest: Vec<&str> = lines.collect();
        return Ok(rest.join("\n"));
    }
    Err(format!("unexpected control reply: {}", first))
}

/// CLI handler for `--iroh-id`, `--iroh-pair`, `--iroh-approve`, `--iroh-clients`, `--iroh-revoke`.
pub fn cmd_iroh_ctl(subcmd: &str, args: &[String]) -> Result<(), String> {
    let mut state_dir: Option<PathBuf> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut i = 2usize;
    while i < args.len() {
        if args[i] == "--iroh-state" && i + 1 < args.len() {
            state_dir = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            positional.push(args[i].clone());
            i += 1;
        }
    }
    let state_dir = match state_dir {
        Some(d) => d,
        None => default_state_dir()?,
    };

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;

    match subcmd {
        "--iroh-id" => {
            if let Ok(reply) = rt.block_on(send_local_iroh_control(&state_dir, "id")) {
                println!("{}", reply);
                return Ok(());
            }
            create_private_dir(&state_dir)?;
            let spec = rt.block_on(async {
                let db = RhoDb::open(db_path(&state_dir));
                let secret = load_or_create_secret(&db).await;
                format_endpoint_spec(&secret)
            });
            println!("{}", spec);
            Ok(())
        }
        "--iroh-pair" => {
            let link = rt.block_on(send_local_iroh_control(&state_dir, "pair"))?;
            println!("{}", link);
            Ok(())
        }
        "--iroh-approve" => {
            let code = positional
                .first()
                .ok_or_else(|| "usage: qwen4-rs --iroh-approve <CODE>".to_string())?;
            let reply = rt.block_on(send_local_iroh_control(
                &state_dir,
                &format!("approve {}", code),
            ))?;
            println!("{}", reply);
            Ok(())
        }
        "--iroh-revoke" => {
            let id = positional
                .first()
                .ok_or_else(|| "usage: qwen4-rs --iroh-revoke <ENDPOINT_ID>".to_string())?;
            let reply = rt.block_on(send_local_iroh_control(
                &state_dir,
                &format!("revoke {}", id),
            ))?;
            println!("{}", reply);
            Ok(())
        }
        "--iroh-clients" => {
            let reply = rt.block_on(send_local_iroh_control(&state_dir, "clients"))?;
            println!("{}", reply);
            Ok(())
        }
        other => Err(format!("unknown iroh command `{}`", other)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read as _, Write as _};

    #[tokio::test]
    async fn embedded_iroh_auth_pairing_remote_ctl_and_http_roundtrip() {
        ensure_crypto_provider();
        let dir = tempfile::tempdir().unwrap();
        let db = RhoDb::open(dir.path().join("iroh.redb"));
        let server_secret = load_or_create_secret(&db).await;
        assert_eq!(
            load_or_create_secret(&db).await.public(),
            server_secret.public()
        );

        let spec = format_endpoint_spec(&server_secret);
        let routing_id = server_secret.derive_routing_key().public();
        let auth = IrohAuth::new(db, server_secret.public());
        let server = Endpoint::builder(iroh::endpoint::presets::N0DisableRelay)
            .secret_key(server_secret.clone())
            .alpns(vec![ALPN.to_vec(), CTL_ALPN.to_vec()])
            .bind()
            .await
            .unwrap();
        let server_addr = server.addr();

        let on_stream = Arc::new(|mut s: StdUnixStream| {
            let mut buf = [0u8; 512];
            let _ = s.read(&mut buf);
            let body = r#"{"status":"ok","model":"inkling"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = s.write_all(resp.as_bytes());
        });

        let accept_ep = server.clone();
        let accept_auth = auth.clone();
        let server_task = tokio::spawn(async move {
            while let Some(incoming) = accept_ep.accept().await {
                let auth = accept_auth.clone();
                let on_stream = Arc::clone(&on_stream);
                let spec = spec.clone();
                let ep_id = accept_ep.id();
                tokio::spawn(async move {
                    handle_incoming_connection(
                        incoming, auth, ep_id, routing_id, spec, on_stream,
                    )
                    .await;
                });
            }
        });

        // 1. Pair client A via one-time PairingKey.
        let pairing_key = auth.mint_pairing_key().await;
        let client_a = Endpoint::builder(iroh::endpoint::presets::N0DisableRelay)
            .secret_key(SecretKey::from_bytes(&[42u8; 32]))
            .bind()
            .await
            .unwrap();
        let conn_a = client_a.connect(server_addr.clone(), ALPN).await.unwrap();
        assert_eq!(
            rho_iroh_auth::authenticate_client(&conn_a, client_a.id(), Some(&pairing_key))
                .await
                .unwrap(),
            ClientAuthResult::Approved
        );

        // Inference roundtrip over ALPN.
        let (mut send, mut recv) = conn_a.open_bi().await.unwrap();
        send.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        send.finish().unwrap();
        let out = recv.read_to_end(64 * 1024).await.unwrap();
        assert!(String::from_utf8(out).unwrap().contains(r#""model":"inkling""#));

        // 2. Unapproved client B gets an enrollment code; client A approves B REMOTELY over CTL_ALPN!
        let client_b = Endpoint::builder(iroh::endpoint::presets::N0DisableRelay)
            .secret_key(SecretKey::from_bytes(&[99u8; 32]))
            .bind()
            .await
            .unwrap();
        let conn_b1 = client_b.connect(server_addr.clone(), ALPN).await.unwrap();
        let ClientAuthResult::EnrollmentRequired(code) =
            rho_iroh_auth::authenticate_client(&conn_b1, client_b.id(), None)
                .await
                .unwrap()
        else {
            panic!("client B should need enrollment");
        };
        conn_b1.close(0u32.into(), b"wait");

        let ctl_a = client_a.connect(server_addr.clone(), CTL_ALPN).await.unwrap();
        assert_eq!(
            rho_iroh_auth::authenticate_client(&ctl_a, client_a.id(), None)
                .await
                .unwrap(),
            ClientAuthResult::Approved
        );
        let (mut cs, mut cr) = ctl_a.open_bi().await.unwrap();
        cs.write_all(format!("approve {}\n", code).as_bytes())
            .await
            .unwrap();
        cs.finish().unwrap();
        let reply = String::from_utf8(cr.read_to_end(8192).await.unwrap()).unwrap();
        assert!(reply.starts_with("OK approved "), "unexpected: {reply}");

        // Now client B connects and is immediately Approved!
        let conn_b2 = client_b.connect(server_addr, ALPN).await.unwrap();
        assert_eq!(
            rho_iroh_auth::authenticate_client(&conn_b2, client_b.id(), None)
                .await
                .unwrap(),
            ClientAuthResult::Approved
        );

        client_a.close().await;
        client_b.close().await;
        server.close().await;
        server_task.abort();
    }
}
