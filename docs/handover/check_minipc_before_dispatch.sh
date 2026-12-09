#!/bin/sh
# 미니PC의 현장 계정에서 설치 전·후 관측값만 수집한다. 장비 합격 판정은 현장 인계서에 남긴다.
set -u

printf '점검 시각: '; date -Is
printf '장비 / 계정: %s / %s\n' "$(hostname)" "$(id -un)"
printf '시스템: '; sed -n 's/^PRETTY_NAME=//p' /etc/os-release
printf 'CPU 아키텍처 (번들 대상 x86_64): '; uname -m

printf 'Python 및 내장 모듈: '
if command -v python3 >/dev/null 2>&1; then
    python3 -B -c 'import platform, sqlite3, ssl; print(platform.python_version(), sqlite3.sqlite_version, ssl.OPENSSL_VERSION)'
else
    echo 'python3 미설치'
fi
printf 'OpenSSL 명령: '; openssl version
printf 'SSH 수신 서비스와 소켓:\n'
systemctl show -p Id -p LoadState -p ActiveState ssh.service ssh.socket
printf '로그인 없이 사용자 서비스 기동: '
loginctl show-user "$(id -un)" -p Linger

printf '\n관제 사용자 서비스 (설치 전에는 없을 수 있음):\n'
systemctl --user show -p Id -p LoadState -p ActiveState -p UnitFileState \
    cctv-minipc-mediamtx.service cctv-minipc-tls-proxy.service cctv-minipc-console.service
printf '\n장착 디스크와 마운트:\n'
lsblk -e 7 -o NAME,TYPE,SIZE,FSTYPE,MOUNTPOINTS
archive_dir=${HOME:?}/CCTV-Data
# 저장 폴더가 없을 때 상위 디스크를 대신 표시하면 현장에서 잘못된 디스크를 인수할 수 있다.
if [ -d "$archive_dir" ]; then
    printf '사건 폴더: %s\n' "$archive_dir"
    findmnt -T "$archive_dir" -n -o SOURCE,FSTYPE,TARGET
    df -hT -- "$archive_dir"
else
    printf '사건 폴더 생성 전 또는 접근 불가: %s\n' "$archive_dir"
fi
