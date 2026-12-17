import re
import shutil
import socket
import stat
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# --- Cấu hình ---
REPO_URL = "https://github.com/peotrannnn/RETECO---Track2.git"
REPO_DIR = Path("RETECO---Track2")
MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"
PORT = 8000
API_KEY = "my-secret"


def run_cmd(cmd, cwd=None):
    print(f"\n>>> Đang chạy: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)


def ensure_cloudflared() -> str:
    existing = shutil.which("cloudflared")
    if existing:
        return existing

    local_bin = Path("cloudflared").resolve()
    if not local_bin.exists():
        print("\n>>> Đang tải cloudflared...")
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        urllib.request.urlretrieve(url, local_bin)
        local_bin.chmod(local_bin.stat().st_mode | stat.S_IEXEC)
    return str(local_bin)


def wait_for_port(port: int, server_proc: subprocess.Popen, timeout: int = 300):
    print(f"\n>>> Đang chờ server khởi động trên cổng {port} (tải & load model)...")
    start = time.time()
    while time.time() - start < timeout:
        if server_proc.poll() is not None:
            raise RuntimeError(f"Server dừng sớm với mã lỗi {server_proc.returncode}")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                print(f">>> Server đã sẵn sàng tại http://127.0.0.1:{port}!")
                return
        time.sleep(2)
    raise TimeoutError(f"Quá thời gian chờ ({timeout}s) server mở cổng {port}.")


# 1. Clone repo (hoặc git pull nếu đã có sẵn)
if not REPO_DIR.exists():
    run_cmd(["git", "clone", REPO_URL])
else:
    print(f">>> Thư mục {REPO_DIR} đã tồn tại, đang cập nhật...")
    run_cmd(["git", "pull"], cwd=REPO_DIR)

# 2. Cài đặt các gói thư viện yêu cầu
run_cmd([
    sys.executable, "-m", "pip", "install", "-q", "-U",
    "sentence-transformers>=5.4.0",
    "transformers>=4.51.0",
    "fastapi",
    "uvicorn",
])

# 3. Chuẩn bị cloudflared
cloudflared_bin = ensure_cloudflared()

# 4. Khởi chạy server rerank ở chế độ background
server_cmd = [
    sys.executable,
    "scripts/kaggle_rerank_server.py",
    "--model", MODEL_NAME,
    "--port", str(PORT),
    "--api-key", API_KEY,
]
print(f"\n>>> Đang khởi chạy server: {' '.join(server_cmd)}")
server_proc = subprocess.Popen(server_cmd, cwd=REPO_DIR)

tunnel_proc = None
try:
    # Đợi model load xong và server mở cổng 8000
    wait_for_port(PORT, server_proc)

    # 5. Mở Cloudflare Tunnel và lọc lấy link public
    tunnel_cmd = [cloudflared_bin, "tunnel", "--url", f"http://127.0.0.1:{PORT}"]
    print(f"\n>>> Đang mở tunnel: {' '.join(tunnel_cmd)}")
    tunnel_proc = subprocess.Popen(
        tunnel_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    url_pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    url_found = False

    for line in tunnel_proc.stdout:
        if not url_found:
            match = url_pattern.search(line)
            if match:
                url_found = True
                print("\n" + "=" * 60)
                print(f"PUBLIC API URL: {match.group(0)}")
                print(f"API KEY       : {API_KEY}")
                print("=" * 60)
                print(">>> Server và Tunnel đang chạy. Nhấn Stop/Ctrl+C để dừng.\n")

        if server_proc.poll() is not None:
            print(f">>> Server đã dừng với mã lỗi {server_proc.returncode}.")
            break

except KeyboardInterrupt:
    print("\n>>> Đang dừng server và tunnel...")
finally:
    for proc in (tunnel_proc, server_proc):
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    print(">>> Đã dọn dẹp tiến trình.")