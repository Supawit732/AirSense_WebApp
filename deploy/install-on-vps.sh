#!/bin/bash
# รัน script นี้บน VPS หลังอัปโหลดไฟล์ไปที่ /opt/airquality แล้ว
# ไม่แตะ web app หรือ database ที่มีอยู่ — ใช้เฉพาะ /opt/airquality และพอร์ต 5001

set -e
cd /opt/airquality

echo "=== ติดตั้ง python3-venv (ถ้ายังไม่มี) ==="
apt-get update -qq
apt-get install -y python3.12-venv 2>/dev/null || apt-get install -y python3-venv

echo "=== สร้าง venv และติดตั้ง dependencies ==="
rm -rf venv
python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt

echo "=== ตั้งค่า systemd service ==="
cp /opt/airquality/deploy/airquality.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable airquality

# ให้ www-data เป็นเจ้าของโฟลเดอร์
chown -R www-data:www-data /opt/airquality

echo "=== เริ่ม service ==="
systemctl start airquality
systemctl status airquality --no-pager

echo ""
echo "AirSense พร้อมใช้ที่ http://$(curl -s ifconfig.me 2>/dev/null || echo 'VPS_IP'):5001"
echo "ไม่มีการแก้ไข web app หรือ database เดิม"
