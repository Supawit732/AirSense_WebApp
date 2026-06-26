#!/bin/bash
# อัปเดตแค่ template ขึ้น VPS (แก้ UI bug ช่องรายวัน) แล้ว restart service
set -e
PROJECT="/Users/supawitleelachayakul/Desktop/Data Minning"
rsync -avz "$PROJECT/templates/index.html" root@72.60.237.205:/opt/airquality/templates/
ssh root@72.60.237.205 "systemctl restart airquality && systemctl status airquality --no-pager"
echo "Done. Refresh http://72.60.237.205:5001 (Ctrl+Shift+R to clear cache)"
