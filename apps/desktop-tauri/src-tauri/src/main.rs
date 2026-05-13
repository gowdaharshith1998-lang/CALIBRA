#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::{
    io::{Read, Write},
    net::TcpStream,
    sync::{Arc, Mutex},
    thread,
    time::Duration,
};

use tauri::{RunEvent, WebviewUrl, WebviewWindowBuilder};
use tauri_plugin_shell::{process::CommandChild, ShellExt};

const CALIBRA_HOST: &str = "127.0.0.1";
const CALIBRA_PORT: u16 = 7000;
const CALIBRA_URL: &str = "http://localhost:7000";
const OLLAMA_HOST: &str = "127.0.0.1";
const OLLAMA_PORT: u16 = 11434;
const OLLAMA_MODEL: &str = "smollm2:360m";

#[derive(Clone, Default)]
struct SidecarProcess {
    child: Arc<Mutex<Option<CommandChild>>>,
}

impl SidecarProcess {
    fn store(&self, child: CommandChild) {
        *self.child.lock().expect("sidecar process mutex poisoned") = Some(child);
    }

    fn kill(&self) {
        if let Some(mut child) = self
            .child
            .lock()
            .expect("sidecar process mutex poisoned")
            .take()
        {
            let _ = child.kill();
        }
    }
}

fn wait_for_health() -> Result<(), String> {
    for _ in 0..240 {
        if http_check_ok(CALIBRA_HOST, CALIBRA_PORT, "/health") {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(250));
    }

    Err("Calibra local API did not become healthy on http://localhost:7000/health".into())
}

fn wait_for_ollama() -> Result<(), String> {
    for _ in 0..240 {
        if ollama_health_ok() {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(250));
    }

    Err("Ollama did not become healthy on http://localhost:11434/api/version".into())
}

fn ollama_health_ok() -> bool {
    http_check_ok(OLLAMA_HOST, OLLAMA_PORT, "/api/version")
}

fn http_check_ok(host: &str, port: u16, path: &str) -> bool {
    let Ok(mut stream) = TcpStream::connect((host, port)) else {
        return false;
    };

    let request = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }

    let mut response = String::new();
    stream.read_to_string(&mut response).is_ok() && response.starts_with("HTTP/1.1 200")
}

fn main() {
    let calibra_sidecar = SidecarProcess::default();
    let calibra_for_setup = calibra_sidecar.clone();
    let calibra_for_exit = calibra_sidecar.clone();
    let ollama_sidecar = SidecarProcess::default();
    let ollama_for_setup = ollama_sidecar.clone();
    let ollama_for_exit = ollama_sidecar.clone();

    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .setup(move |app| {
            if !ollama_health_ok() {
                let (mut ollama_events, ollama_child) =
                    app.shell().sidecar("ollama")?.args(["serve"]).spawn()?;
                ollama_for_setup.store(ollama_child);

                tauri::async_runtime::spawn(async move {
                    while ollama_events.recv().await.is_some() {}
                });

                wait_for_ollama()
                    .map_err(|message| tauri::Error::Anyhow(anyhow::anyhow!(message)))?;
            }

            let pull_status = tauri::async_runtime::block_on(async {
                app.shell()
                    .sidecar("ollama")?
                    .args(["pull", OLLAMA_MODEL])
                    .status()
                    .await
            })?;
            if !pull_status.success() {
                return Err(tauri::Error::Anyhow(anyhow::anyhow!(
                    "failed to pull required Ollama model {OLLAMA_MODEL}"
                )));
            }

            let (mut events, child) = app
                .shell()
                .sidecar("calibra-launcher")?
                .args(["--host", CALIBRA_HOST, "--port", "7000", "--no-browser"])
                .spawn()?;

            calibra_for_setup.store(child);

            tauri::async_runtime::spawn(async move { while events.recv().await.is_some() {} });

            wait_for_health().map_err(|message| tauri::Error::Anyhow(anyhow::anyhow!(message)))?;

            WebviewWindowBuilder::new(
                app,
                "main",
                WebviewUrl::External(CALIBRA_URL.parse().expect("valid Calibra URL")),
            )
            .title("Calibra")
            .inner_size(1280.0, 800.0)
            .min_inner_size(1080.0, 720.0)
            .build()?;

            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("failed to build Calibra desktop app")
        .run(move |_app_handle, event| {
            if matches!(event, RunEvent::Exit) {
                calibra_for_exit.kill();
                ollama_for_exit.kill();
            }
        });
}
