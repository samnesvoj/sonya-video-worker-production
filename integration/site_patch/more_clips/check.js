// «Ещё клипы» headless check: site + Mini App, result page + Работы, 320..430 (+1440), dark/light. Mocked API only.
// node check.js OUTDIR  -> screenshots + asserts (exit 1 on failure)
const { chromium } = require(process.env.HOME + '/SONYA/glass2/work/node_modules/playwright');
const fs = require('fs'), path = require('path');
const CH = process.env.HOME + '/Library/Caches/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-mac-arm64/chrome-headless-shell';
const OUT = process.argv[2] || '/tmp/more-shots'; fs.mkdirSync(OUT, { recursive: true });
const M = process.env.HOME + '/SONYA/moreclips/';
const ROOTS = [M + 'site-new', M + 'site-full'];
const CT = { '.html': 'text/html; charset=utf-8', '.js': 'application/javascript', '.mjs': 'application/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.webp': 'image/webp', '.jpg': 'image/jpeg', '.png': 'image/png', '.woff2': 'font/woff2', '.json': 'application/json' };
const USER = { user_id: 'u1', id: 'u1', email: 'friend@example.com', plan_type: 'free', plan_status: 'active', free_video_limit: 3, free_video_used: 1, subscriptions: [] };
const ROOT = 'aaaaaaaa-0000-0000-0000-000000000001', K1 = 'bbbbbbbb-0000-0000-0000-000000000002', K2 = 'cccccccc-0000-0000-0000-000000000003';
const more = (o) => Object.assign({ available: true, root_job_id: ROOT, free: false, units: 1, next_index: 3, index: null }, o);
const JOBS = [
  { id: K2, mode: 'virality', status: 'processing', clip_count: 0, created_at: '2026-12-01T12:20:00Z', params: { clipType: 'virality' }, more: more({ available: false, index: 2 }) },
  { id: K1, mode: 'virality', status: 'completed', clip_count: 2, created_at: '2026-12-01T12:10:00Z', params: { clipType: 'virality' }, more: more({ index: 1, notice: 'Новых сильных моментов мало — попробуйте другой режим' }) },
  { id: ROOT, mode: 'virality', status: 'completed', clip_count: 8, created_at: '2026-12-01T12:00:00Z', original_filename: 'Мой длинный подкаст про монтаж.mp4', params: { clipType: 'virality' }, more: more({}) },
];
const CLIP = { url: 'https://sonya.group/x.png', download_url: 'https://sonya.group/x.png', preview_url: null, poster_url: null };
const ASSERT = (sel) => {
  const W = innerWidth, f = []; if (document.documentElement.scrollWidth > W + 1) f.push('scrollWidth ' + document.documentElement.scrollWidth);
  const boxes = document.querySelectorAll(sel); if (!boxes.length) return ['no ' + sel];
  for (const box of boxes) for (const el of [box, ...box.querySelectorAll('*')]) { const r = el.getBoundingClientRect(); if (!r.width || el.closest('[hidden]')) continue;
    if (r.left < -0.5 || r.right > W + 0.5) f.push((el.className || el.tagName) + ' ' + Math.round(r.left) + '..' + Math.round(r.right));
    if (el.matches('.mc-cta') && r.height < 44) f.push('cta height ' + r.height); }
  return f.slice(0, 5);
};
(async () => {
  const b = await chromium.launch({ executablePath: CH }); let bad = 0; const posts = [];
  for (const page of ['site', 'miniapp']) for (const theme of ['dark', 'light']) for (const w of [320, 360, 390, 430, 1440]) for (const scene of ['works', 'result', 'child']) {
    if (page === 'miniapp' && w === 1440) continue;
    const mob = w < 700;
    const ctx = await b.newContext({ viewport: { width: w, height: mob ? 844 : 900 }, deviceScaleFactor: 2, isMobile: mob, hasTouch: mob });
    await ctx.addInitScript(t => { try { localStorage.setItem('theme', t); localStorage.setItem('sonya_cookie_consent', JSON.stringify({ version: 1, choice: 'necessary', categories: { necessary: true, analytics: false, marketing: false }, ts: Date.now() })); } catch (e) {} }, theme);
    const p = await ctx.newPage(); const errs = [];
    p.on('pageerror', e => errs.push(String(e).slice(0, 160)));
    await p.route('**/*', async r => {
      const u = new URL(r.request().url());
      if (u.host === 'static.sonya.group' && u.pathname.startsWith('/releases/')) { const f = path.join(M + 'site-full/static-mirror', u.pathname); if (fs.existsSync(f)) return r.fulfill({ status: 200, contentType: CT[path.extname(f)] || 'application/octet-stream', body: fs.readFileSync(f) }); }
      if (u.host !== 'sonya.group') return r.fulfill({ status: 404, body: '' });
      const j = (s, o) => r.fulfill({ status: s, contentType: 'application/json', body: JSON.stringify(o) });
      if (u.pathname.startsWith('/api/')) {
        if (u.pathname === '/api/auth/me') return j(200, USER);
        if (u.pathname === '/api/generation/jobs') return j(200, { jobs: JOBS });
        let m;
        if ((m = u.pathname.match(/^\/api\/generation\/jobs\/([^/]+)\/result-url$/))) return j(200, { clips: m[1] === ROOT ? Array(8).fill(CLIP) : Array(2).fill(CLIP) });
        if ((m = u.pathname.match(/^\/api\/generation\/jobs\/([^/]+)\/more$/))) {
          if (r.request().method() === 'POST') { posts.push(r.request().headers()['idempotency-key']); return j(202, { job_id: 'new', status: 'queued', more_index: 3, billing: 'paid', units: 1 }); }
          return j(200, { available: true, free: false, units: 1, next_index: 3, root_job_id: ROOT });
        }
        if ((m = u.pathname.match(/^\/api\/generation\/jobs\/([^/]+)$/))) return j(200, JOBS.find(x => x.id === m[1]) || {});
        return j(200, {});
      }
      for (const root of ROOTS) { let f = path.join(root, decodeURIComponent(u.pathname)); if (u.pathname.endsWith('/')) f = path.join(f, 'index.html');
        if (fs.existsSync(f) && fs.statSync(f).isFile()) return r.fulfill({ status: 200, contentType: CT[path.extname(f)] || 'application/octet-stream', body: fs.readFileSync(f) }); }
      return r.fulfill({ status: 404, body: '' });
    });
    const base = page === 'site' ? 'https://sonya.group/' : 'https://sonya.group/miniapp/';
    await p.goto(base + (scene === 'works' ? '#/gallery' : ''), { waitUntil: 'load', timeout: 120000 }); await p.waitForTimeout(1500);
    let sel;
    if (scene === 'works') {
      await p.waitForSelector('.gl-card', { timeout: 15000 }).catch(() => errs.push('no gallery cards'));
      await p.waitForTimeout(1200); sel = '.gl-list';
      const st = await p.evaluate(() => ({ boxes: document.querySelectorAll('.gl-card .mc-box').length, tags: [...document.querySelectorAll('.gl-tag')].map(x => x.textContent), kids: document.querySelectorAll('.gl-card.mc-child').length }));
      if (st.boxes < 1 || st.kids !== 2 || !st.tags.join().includes('#1')) errs.push('works ' + JSON.stringify(st));
    } else {
      const job = scene === 'result' ? JOBS[2] : JOBS[1];
      await p.evaluate((job) => { if (typeof showPage === 'function') showPage('result'); window.SonyaMore.onResult(job); }, job);
      await p.waitForSelector('#mc-result .mc-cta', { timeout: 10000 }).catch(() => errs.push('no result CTA'));
      await p.waitForTimeout(1500); sel = '#mc-result';
      const st = await p.evaluate(() => ({ groups: [...document.querySelectorAll('.mc-gname')].map(x => x.textContent), price: (document.querySelector('#mc-result .mc-price') || {}).textContent }));
      if (st.groups.join() !== 'Ещё клипы #1,Ещё клипы #2' || !/Спишется 1 обработка/.test(st.price || '')) errs.push('result ' + JSON.stringify(st));
      if (scene === 'result' && w === 390 && theme === 'dark' && page === 'site') {
        await p.click('#mc-result .mc-cta'); await p.click('#mc-result .mc-cta').catch(() => {}); await p.waitForTimeout(800);
        if (posts.length !== 1) errs.push('posts ' + posts.length);
      }
    }
    const res = await p.evaluate(ASSERT, sel);
    const ok = !res.length && !errs.length; if (!ok) bad++;
    console.log(page, scene, theme, w, ok ? 'OK' : 'FAIL ' + JSON.stringify(res) + ' ' + errs.join(' | '));
    if ([320, 390, 1440].includes(w)) await p.screenshot({ path: `${OUT}/${page}_${scene}_${theme}_${w}.png`, fullPage: true });
    await ctx.close();
  }
  await b.close(); console.log('bad', bad); process.exit(bad ? 1 : 0);
})();
