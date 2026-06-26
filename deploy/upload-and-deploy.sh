#!/bin/bash
# รันจากเครื่องคุณ (Mac) — จะอัปโหลดไฟล์แล้ว SSH เข้าไปติดตั้งบน VPS
# ใช้: ./deploy/upload-and-deploy.sh
# ถ้า SSH ถามรหัสผ่าน ให้ใส่รหัสผ่านของ root@72.60.237.205

set -e
VPS="root@72.60.237.205"
# โปรเจกต์ refactor อยู่ใน airsense_refactor
PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "$0")/../airsense_refactor" && pwd)}"
REMOTE_DIR="/opt/airquality"

echo "=== 1. อัปโหลดโปรเจกต์ไปที่ ${VPS}:${REMOTE_DIR} (ไม่แตะ web app / database อื่น) ==="
rsync -avz --exclude 'venv' --exclude '__pycache__' --exclude '*.pyc' --exclude '.git' \
  "${PROJECT_DIR}/" "${VPS}:${REMOTE_DIR}/"

echo "=== 2. บน VPS: ติดตั้งและเปิด service AirSense (พอร์ต 5001 เท่านั้น) ==="
ssh "$VPS" "bash -s" << 'REMOTE'
set -e
cd /opt/airquality

# ติดตั้ง python3-venv ถ้ายังไม่มี (Debian/Ubuntu)
if ! python3 -m venv --help >/dev/null 2>&1; then
  apt-get update -qq
  apt-get install -y python3.12-venv 2>/dev/null || apt-get install -y python3-venv
fi

# ติดตั้ง Python venv + dependencies ถ้ายังไม่มี
if [ ! -d venv ] || [ ! -f venv/bin/python3 ]; then
  rm -rf venv
  python3 -m venv venv
  ./venv/bin/pip install --upgrade pip
  ./venv/bin/pip install -r requirements.txt
fi

# systemd: copy unit ถ้ายังไม่มี
if [ ! -f /etc/systemd/system/airquality.service ]; then
  cp /opt/airquality/deploy/airquality.service /etc/systemd/system/
  systemctl daemon-reload
  systemctl enable airquality
fi

# ให้ www-data เป็นเจ้าของ (ถ้ามีคำสั่ง chown)
chown -R www-data:www-data /opt/airquality 2>/dev/null || true

systemctl restart airquality
sleep 1
systemctl status airquality --no-pager || true
echo ""
echo "AirSense รันที่ http://72.60.237.205:5001 (ไม่แตะ web/database เดิม)"
REMOTE

echo "=== เสร็จ ==="
