#!/bin/bash
# «Ещё клипы» (2026-12-01): API + tg-deliver + site + Mini App on 217. Worker release is a separate step (fleet.env).
# Usage: /root/moreclips-stage/deploy-moreclips.sh   (from /root/moreclips-stage). Rollback: /root/rollback-moreclips.sh
set -euo pipefail
S=/root/moreclips-stage; TS=$(date +%Y%m%d-%H%M%S); B=/root/backups/moreclips-$TS; W=/var/www/sonya; A=/opt/sonya
# 1) live files must be exactly what this release was built on
declare -A BASE=([param_guard.py]=038666cfde952adf603e20db324bb939765ffdb2f8a1388af736e55bf37d61ee
 [prod_generation_api.py]=49fcc7139e7bfbb0839b4da972b1b29d943adc214272fd0996335fee7f64bae0
 [tg_deliver.py]=91ee6f19f571c692095f3ff0aeef5ef44f6c0fd1a97199446d50e70eff0a42a3)
for f in "${!BASE[@]}"; do [ "$(sha256sum $A/scripts/$f | cut -c1-64)" = "${BASE[$f]}" ] || { echo "ABORT: $f changed on server"; exit 1; }; done
declare -A WBASE=([index.html]=24fc8c34dbe02410c3cbf86a239acd75101f006e119ee60963ac4e7231a84840 [app.js]=1a9107df287814ae9ab28f0e2be99bbdd95dbc22296e8f150e53aa0b88203c13
 [app-shell.js]=0064dee612694fe75f8598fac3842d6a03b554ecae8e755a0cae05b37f60a572 [gallery/gallery.js]=fd90118abf9c49bd109bae81e8a6d969d89a18e70f85490ae0cf5c0c196fcf2c
 [miniapp/index.html]=41bcad4baba668fc5362172108065d1d47ea271f7eafb2694cc1a2597a6709eb [opencut.html]=03647d9bba2172b6c876e993b9f4106d016c092cc84497fd2c6c7eb6c3677bd9
 [streamer-mode.html]=459e8643abc0ba1a6dd6bb49de5f286ecb578538585ee7764971163687b4f105)
for f in "${!WBASE[@]}"; do [ "$(sha256sum $W/$f | cut -c1-64)" = "${WBASE[$f]}" ] || { echo "ABORT: site $f changed"; exit 1; }; done
# 2) backup
mkdir -p $B/scripts $B/site/gallery $B/site/miniapp
cp -a $A/scripts/{param_guard,prod_generation_api,tg_deliver}.py $B/scripts/
for f in "${!WBASE[@]}"; do cp -a $W/$f $B/site/$f; done
cp -a $A/.env.local $B/env.local
# 3) rollback script
cat > /root/rollback-moreclips.sh <<RB
#!/bin/bash
# rollback «Ещё клипы» (deployed $TS): API, tg-deliver, site, Mini App (+ worker release if fleet.env was saved)
set -e
install -m0644 $B/scripts/*.py $A/scripts/
rm -f $A/scripts/more_clips_routes.py $A/tests/test_more_clips_api.py $A/tests/test_tg_deliver_more.py
cp -a $B/env.local $A/.env.local
for f in ${!WBASE[@]}; do install -m0644 $B/site/\$f $W/\$f; done
rm -rf $W/more
systemctl restart sonya-api sonya-tg-deliver
if [ -f $B/fleet.env ]; then cp -a $B/fleet.env /etc/sonya-fleet/fleet.env; systemctl restart sonya-fleet; fi
sleep 5; systemctl is-active sonya-api sonya-tg-deliver sonya-fleet
echo "rolled back more-clips: \$(grep ^SONYA_RELEASE_SHA /etc/sonya-fleet/fleet.env)"
RB
chmod 700 /root/rollback-moreclips.sh
echo "$B" > /root/moreclips-backup-dir
# 4) compile check in a scratch copy, then install
T=$(mktemp -d); cp -a $A/scripts $T/; cp $S/api/*.py $T/scripts/
$A/.venv/bin/python -m py_compile $T/scripts/more_clips_routes.py $T/scripts/param_guard.py $T/scripts/prod_generation_api.py $T/scripts/tg_deliver.py
rm -rf $T
install -m0644 $S/api/*.py $A/scripts/; install -m0644 $S/tests/*.py $A/tests/
grep -q '^SONYA_MORE_CLIPS=' $A/.env.local || printf '\n# 2026-12-01 «Ещё клипы»\nSONYA_MORE_CLIPS=on\nSONYA_MORE_CLIPS_FREE=1\nSONYA_MORE_CLIPS_COST=1\n' >> $A/.env.local
systemctl restart sonya-api
ok=0; for i in $(seq 1 30); do sleep 1; curl -fsS -o /dev/null http://127.0.0.1:8000/health && { ok=1; break; }; done
if [ $ok != 1 ]; then echo "API not healthy -> rollback"; /root/rollback-moreclips.sh; exit 1; fi
code=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/api/generation/jobs/x/more)
echo "GET more without session -> $code (want 401)"
systemctl restart sonya-tg-deliver
# 5) site
mkdir -p $W/more
install -m0644 $S/site/more/* $W/more/
for f in "${!WBASE[@]}"; do install -m0644 $S/site/$f $W/$f; done
sleep 3; systemctl is-active sonya-api sonya-tg-deliver
echo "deployed more-clips $TS, backup $B"
