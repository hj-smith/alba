use reqwest::Client;
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader},
    net::SocketAddr,
    process::{Command, Stdio},
};
use tokio::net::TcpStream;

struct GuardedChild(std::process::Child);
impl Drop for GuardedChild {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[tokio::test]
async fn alba_cli_sync_server_serves_pairing_and_share_page() {
    let dir = tempfile::tempdir().unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_alba"));
    command
        .args(["sync-server", "--bind", "127.0.0.1:0", "--pair", "--data"])
        .arg(dir.path())
        .stdout(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let mut process = GuardedChild(command.spawn().unwrap());
    let mut lines = BufReader::new(process.0.stdout.take().unwrap()).lines();
    let code = lines
        .next()
        .unwrap()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .chars()
        .take(6)
        .collect::<String>();
    let addr: SocketAddr = lines
        .next()
        .unwrap()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .split_once('，')
        .unwrap()
        .0
        .parse()
        .unwrap();

    let client = Client::builder().no_proxy().build().unwrap();
    let grant: Value = client
        .post(format!("http://{addr}/api/device-pair/exchange"))
        .json(&json!({"code": code, "deviceName": "iPhone 17", "platform": "ios"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(grant["token"].is_string());

    let share = client
        .get(format!("http://{addr}/share"))
        .send()
        .await
        .unwrap();
    assert_eq!(share.status(), 200);

    drop(process);
    assert!(TcpStream::connect(addr).await.is_err());
}
