#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::{
    collections::HashSet,
    io::{Read, Write},
    net::TcpStream,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread,
    time::Duration,
};

use sysinfo::{Pid, ProcessesToUpdate, System};
use tauri::{AppHandle, RunEvent, WebviewUrl, WebviewWindowBuilder};
use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};
use tauri_plugin_shell::{
    process::{CommandChild, CommandEvent},
    ShellExt,
};
use tauri_plugin_updater::UpdaterExt;

const CALIBRA_HOST: &str = "127.0.0.1";
const CALIBRA_PORT: u16 = 7000;
const CALIBRA_URL: &str = "http://localhost:7000";
const OLLAMA_HOST: &str = "127.0.0.1";
const OLLAMA_PORT: u16 = 11434;
const OLLAMA_MODEL: &str = "smollm2:360m";
const CALIBRA_MEMORY_LIMIT_MB: u64 = 4096;
const OLLAMA_MEMORY_LIMIT_MB: u64 = 3072;
const WATCHDOG_INTERVAL: Duration = Duration::from_secs(2);
const MB: u64 = 1024 * 1024;

#[derive(Clone, Default)]
struct RuntimeState {
    shutting_down: Arc<AtomicBool>,
}

impl RuntimeState {
    fn begin_shutdown(&self) {
        self.shutting_down.store(true, Ordering::SeqCst);
    }

    fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::SeqCst)
    }
}

#[derive(Clone, Default)]
struct SidecarProcess {
    child: Arc<Mutex<Option<CommandChild>>>,
    pid: Arc<Mutex<Option<u32>>>,
}

impl SidecarProcess {
    fn store(&self, child: CommandChild) {
        *self.pid.lock().expect("sidecar pid mutex poisoned") = Some(child.pid());
        *self.child.lock().expect("sidecar process mutex poisoned") = Some(child);
    }

    fn pid(&self) -> Option<u32> {
        *self.pid.lock().expect("sidecar pid mutex poisoned")
    }

    fn kill(&self) {
        if let Some(child) = self
            .child
            .lock()
            .expect("sidecar process mutex poisoned")
            .take()
        {
            let _ = child.kill();
        }
        *self.pid.lock().expect("sidecar pid mutex poisoned") = None;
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

fn bytes_to_mb_ceil(bytes: u64) -> u64 {
    if bytes == 0 {
        return 0;
    }
    bytes.div_ceil(MB)
}

fn process_tree_memory_bytes(system: &mut System, root_pid: u32) -> Option<u64> {
    system.refresh_processes(ProcessesToUpdate::All, true);
    let root = Pid::from_u32(root_pid);
    system.process(root)?;

    let mut visited = HashSet::new();
    Some(process_memory_bytes(system, root, &mut visited))
}

fn process_memory_bytes(system: &System, pid: Pid, visited: &mut HashSet<Pid>) -> u64 {
    if !visited.insert(pid) {
        return 0;
    }

    let own = system
        .process(pid)
        .map(|process| process.memory())
        .unwrap_or(0);
    let children = system
        .processes()
        .iter()
        .filter_map(|(candidate_pid, process)| {
            if process.parent() == Some(pid) {
                Some(process_memory_bytes(system, *candidate_pid, visited))
            } else {
                None
            }
        })
        .sum::<u64>();
    own + children
}

fn exit_for_runtime_failure(app: &AppHandle, state: &RuntimeState, message: String) {
    if state.is_shutting_down() {
        return;
    }
    eprintln!("Calibra runtime failure: {message}");
    state.begin_shutdown();
    app.exit(1);
}

fn start_memory_watchdog(
    app: AppHandle,
    state: RuntimeState,
    sidecars: Vec<(&'static str, SidecarProcess, u64)>,
) {
    thread::spawn(move || {
        let mut system = System::new();
        while !state.is_shutting_down() {
            thread::sleep(WATCHDOG_INTERVAL);
            for (name, sidecar, limit_mb) in &sidecars {
                let Some(pid) = sidecar.pid() else {
                    continue;
                };
                let Some(bytes) = process_tree_memory_bytes(&mut system, pid) else {
                    continue;
                };
                let used_mb = bytes_to_mb_ceil(bytes);
                if used_mb > *limit_mb {
                    let message = format!(
                        "{name} exceeded memory limit: {used_mb} MB used, {limit_mb} MB allowed"
                    );
                    sidecar.kill();
                    exit_for_runtime_failure(&app, &state, message);
                    return;
                }
            }
        }
    });
}

fn spawn_update_check(app: AppHandle) {
    tauri::async_runtime::spawn(async move {
        match app.updater() {
            Ok(updater) => match updater.check().await {
                Ok(Some(update)) => {
                    let notes = update.body.clone().unwrap_or_default();
                    let message = if notes.trim().is_empty() {
                        format!("Calibra {} is available. Install it now?", update.version)
                    } else {
                        format!(
                            "Calibra {} is available.\n\n{}\n\nInstall it now?",
                            update.version, notes
                        )
                    };
                    let install = app
                        .dialog()
                        .message(message)
                        .title("Calibra update available")
                        .kind(MessageDialogKind::Info)
                        .buttons(MessageDialogButtons::OkCancelCustom(
                            "Install".into(),
                            "Later".into(),
                        ))
                        .blocking_show();
                    if install {
                        if let Err(error) = update.download_and_install(|_, _| {}, || {}).await {
                            eprintln!("Calibra updater install failed: {error}");
                        } else {
                            app.request_restart();
                        }
                    }
                }
                Ok(None) => {}
                Err(error) => eprintln!("Calibra updater check failed: {error}"),
            },
            Err(error) => eprintln!("Calibra updater initialization failed: {error}"),
        }
    });
}

fn main() {
    let runtime_state = RuntimeState::default();
    let state_for_setup = runtime_state.clone();
    let state_for_exit = runtime_state.clone();
    let calibra_sidecar = SidecarProcess::default();
    let calibra_for_setup = calibra_sidecar.clone();
    let calibra_for_exit = calibra_sidecar.clone();
    let ollama_sidecar = SidecarProcess::default();
    let ollama_for_setup = ollama_sidecar.clone();
    let ollama_for_exit = ollama_sidecar.clone();

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .setup(move |app| {
            let app_handle = app.handle().clone();
            if !ollama_health_ok() {
                let (mut ollama_events, ollama_child) = app
                    .shell()
                    .sidecar("ollama")?
                    .env("OLLAMA_HOST", "127.0.0.1:11434")
                    .env("OLLAMA_MAX_LOADED_MODELS", "1")
                    .env("OLLAMA_NUM_PARALLEL", "1")
                    .args(["serve"])
                    .spawn()?;
                ollama_for_setup.store(ollama_child);

                let app_for_ollama = app_handle.clone();
                let state_for_ollama = state_for_setup.clone();
                tauri::async_runtime::spawn(async move {
                    while let Some(event) = ollama_events.recv().await {
                        if let CommandEvent::Terminated(payload) = event {
                            exit_for_runtime_failure(
                                &app_for_ollama,
                                &state_for_ollama,
                                format!(
                                    "ollama exited unexpectedly: code={:?} signal={:?}",
                                    payload.code, payload.signal
                                ),
                            );
                            break;
                        }
                    }
                });

                wait_for_ollama().map_err(|message| anyhow::anyhow!(message))?;
            }

            let pull_status = tauri::async_runtime::block_on(async {
                app.shell()
                    .sidecar("ollama")?
                    .args(["pull", OLLAMA_MODEL])
                    .status()
                    .await
            })?;
            if !pull_status.success() {
                return Err(
                    anyhow::anyhow!("failed to pull required Ollama model {OLLAMA_MODEL}").into(),
                );
            }

            let calibra_limit_arg = CALIBRA_MEMORY_LIMIT_MB.to_string();
            let (mut events, child) = app
                .shell()
                .sidecar("calibra-launcher")?
                .args([
                    "--host",
                    CALIBRA_HOST,
                    "--port",
                    "7000",
                    "--no-browser",
                    "--memory-limit-mb",
                    &calibra_limit_arg,
                    "--watchdog-interval-s",
                    "2.0",
                ])
                .spawn()?;

            calibra_for_setup.store(child);

            let app_for_calibra = app_handle.clone();
            let state_for_calibra = state_for_setup.clone();
            tauri::async_runtime::spawn(async move {
                while let Some(event) = events.recv().await {
                    if let CommandEvent::Terminated(payload) = event {
                        exit_for_runtime_failure(
                            &app_for_calibra,
                            &state_for_calibra,
                            format!(
                                "calibra launcher exited unexpectedly: code={:?} signal={:?}",
                                payload.code, payload.signal
                            ),
                        );
                        break;
                    }
                }
            });

            start_memory_watchdog(
                app_handle.clone(),
                state_for_setup.clone(),
                vec![
                    (
                        "calibra launcher",
                        calibra_for_setup.clone(),
                        CALIBRA_MEMORY_LIMIT_MB,
                    ),
                    ("ollama", ollama_for_setup.clone(), OLLAMA_MEMORY_LIMIT_MB),
                ],
            );

            wait_for_health().map_err(|message| anyhow::anyhow!(message))?;
            spawn_update_check(app_handle);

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
                state_for_exit.begin_shutdown();
                calibra_for_exit.kill();
                ollama_for_exit.kill();
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_to_mb_ceil_rounds_up_partial_megabytes() {
        assert_eq!(bytes_to_mb_ceil(0), 0);
        assert_eq!(bytes_to_mb_ceil(MB), 1);
        assert_eq!(bytes_to_mb_ceil(MB + 1), 2);
    }
}
