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
        if health_check_ok() {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(250));
    }

    Err("Calibra local API did not become healthy on http://localhost:7000/health".into())
}

fn health_check_ok() -> bool {
    let Ok(mut stream) = TcpStream::connect((CALIBRA_HOST, CALIBRA_PORT)) else {
        return false;
    };

    let request = b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    if stream.write_all(request).is_err() {
        return false;
    }

    let mut response = String::new();
    stream.read_to_string(&mut response).is_ok() && response.starts_with("HTTP/1.1 200")
}

fn main() {
    let sidecar = SidecarProcess::default();
    let sidecar_for_setup = sidecar.clone();
    let sidecar_for_exit = sidecar.clone();

    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .setup(move |app| {
            let (mut events, child) = app
                .shell()
                .sidecar("calibra-launcher")?
                .args(["--host", CALIBRA_HOST, "--port", "7000", "--no-browser"])
                .spawn()?;

            sidecar_for_setup.store(child);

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
                sidecar_for_exit.kill();
            }
        });
}
