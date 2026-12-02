/* «Ещё клипы» (owner 2026-12-01): new clips from the SAME video, never the moments already made.
   API: GET/POST /api/generation/jobs/{id}/more (scripts/more_clips_routes.py); every job in GET /api/generation/jobs
   and GET /api/generation/jobs/{id} carries `more` {available, free, units, next_index, root_job_id, index, notice}.
   Used by the result page (app.js showRealResult -> SonyaMore.onResult) and «Работы» (gallery.js).
   Look = glass2 (/glass2.css, the «Войти в SONYA» modal): well + pill CTA. Text goes in via textContent only. */
(function () {
	'use strict';
	var API = (window.SONYA_API_BASE || '/api').replace(/\/$/, '');
	var STEP = { queued: 12, source_wait: 18, claimed: 32, downloading: 40, processing: 58, model_downloading: 50,
		mode_running: 85, analyzing: 70, assembling: 90, uploading_result: 95, completed: 100 };
	var TERMINAL = { completed: 1, failed: 1, cancelled: 1 };

	function el(tag, cls, text) {
		var e = document.createElement(tag);
		if (cls) e.className = cls;
		if (text != null) e.textContent = text;
		return e;
	}
	function plural(n, one, few, many) {
		var m10 = n % 10, m100 = n % 100;
		if (m10 === 1 && m100 !== 11) return one;
		if (m10 >= 2 && m10 <= 4 && (m100 < 12 || m100 > 14)) return few;
		return many;
	}
	function clipsWord(n) { return n + ' ' + plural(n, 'клип', 'клипа', 'клипов'); }
	function priceText(m) {
		if (!m) return '';
		if (m.free) return 'Бесплатно — первый раз для этого видео';
		var u = Number(m.units || 1);
		return 'Спишется ' + u + ' ' + plural(u, 'обработка', 'обработки', 'обработок');
	}
	function key(jobId) {
		var r = (window.crypto && crypto.randomUUID) ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(16).slice(2);
		return 'more-' + String(jobId).slice(0, 8) + '-' + r.replace(/[^A-Za-z0-9-]/g, '').slice(0, 36);
	}
	function req(path, opts) {
		return fetch(API + path, Object.assign({ credentials: 'include' }, opts || {})).then(function (res) {
			return res.json().catch(function () { return {}; }).then(function (data) { return { res: res, data: data }; });
		});
	}
	function statusText(st) {
		return { queued: 'В очереди', source_wait: 'Скачиваем видео…', claimed: 'Готовим сервер', downloading: 'Загружаем видео',
			processing: 'Обрабатываем', mode_running: 'Ищем новые моменты', completed: 'Готово', failed: 'Не получилось',
			cancelled: 'Отменено' }[st] || 'Обрабатываем';
	}
	function E() { return typeof elements !== 'undefined' ? elements : null; }    // app.js result-page nodes
	function themed(node) {           // glass2 vars live on .g2-root
		node.classList.add('g2-root');
		return node;
	}

	/* The box: [title + line] + CTA «Ещё клипы» + price line + message line. opts.compact = CTA + price only (Работы). */
	function box(job, onCreated, opts) {
		opts = opts || {};
		var m = job && job.more;
		if (!job || !job.id || (m && m.available === false)) return null;
		var wrap = themed(el('div', 'mc-box'));
		wrap.setAttribute('data-more-for', job.id);
		if (!opts.compact) {
			wrap.appendChild(el('h3', 'mc-title', 'Ещё клипы из этого видео'));
			wrap.appendChild(el('p', 'mc-sub', 'SONYA найдёт новые моменты — без повторов уже сделанных клипов.'));
		}
		var btn = el('button', 'mc-cta', 'Ещё клипы');
		btn.type = 'button';
		var price = el('span', 'mc-price', m ? priceText(m) : '');
		if (m && m.free) price.classList.add('is-free');
		var msg = el('span', 'mc-msg');
		msg.setAttribute('aria-live', 'polite');
		wrap.appendChild(btn); wrap.appendChild(price); wrap.appendChild(msg);
		if (!m) {                       // a job object without the summary: ask the server
			req('/generation/jobs/' + encodeURIComponent(job.id) + '/more').then(function (r) {
				if (!r.res.ok || !r.data.available) { wrap.remove(); return; }
				price.textContent = priceText(r.data);
				price.classList.toggle('is-free', !!r.data.free);
			}).catch(function () {});
		}
		var idem = null;
		btn.addEventListener('click', function () {
			if (btn.disabled) return;
			btn.disabled = true; msg.textContent = '';
			btn.textContent = 'Запускаем…';
			idem = idem || key(job.id);  // a double tap / a retry after a network error = the same request
			req('/generation/jobs/' + encodeURIComponent(job.id) + '/more', { method: 'POST', headers: { 'Idempotency-Key': idem } })
				.then(function (r) {
					var d = r.data || {}, det = d.detail || {};
					if (r.res.status === 202 || r.res.ok) {
						btn.textContent = 'Запущено';
						msg.textContent = 'Ещё клипы #' + (d.more_index || '') + ' — ' + (d.billing === 'free' ? 'бесплатно' : 'списана ' +
							(d.units || 1) + ' ' + plural(d.units || 1, 'обработка', 'обработки', 'обработок'));
						if (window.SonyaQuota && window.SonyaQuota.refreshLaunch) { try { window.SonyaQuota.refreshLaunch(true); } catch (e) {} }
						if (onCreated) onCreated(d);
						return;
					}
					idem = null;
					btn.disabled = false; btn.textContent = 'Ещё клипы';
					if (r.res.status === 402) {
						msg.textContent = det.message || 'Обработки закончились — выберите тариф.';
						if (typeof window.openPaywallModal === 'function') {
							try { window.openPaywallModal({ mode: job.mode === 'streamer' ? 'streamer' : 'cut' }); } catch (e) {}
						}
					} else if (r.res.status === 401) {
						msg.textContent = 'Войдите в аккаунт и нажмите ещё раз.';
					} else if (r.res.status === 429) {
						msg.textContent = 'Слишком часто — попробуйте через минуту.';
					} else {
						msg.textContent = det.message || 'Не получилось запустить. Попробуйте ещё раз.';
					}
				})
				.catch(function () {
					btn.disabled = false; btn.textContent = 'Ещё клипы';
					msg.textContent = 'Нет связи. Проверьте интернет и нажмите ещё раз.';
				});
		});
		return wrap;
	}

	function family(rootId) {
		return req('/generation/jobs?limit=100').then(function (r) {
			var jobs = (r.data && r.data.jobs) || [];
			return jobs.filter(function (j) { return j.more && j.more.root_job_id === rootId && j.id !== rootId; })
				.sort(function (a, b) { return (a.more.index || 0) - (b.more.index || 0); });
		});
	}
	function clipsOf(jobId) {
		return req('/generation/jobs/' + encodeURIComponent(jobId) + '/result-url').then(function (r) {
			return ((r.data && r.data.clips) || []).map(function (c) {
				return { url: c.url || '', dlUrl: c.download_url || '', label: null, duration: null, preview: c.preview_url, poster: c.poster_url };
			}).filter(function (c) { return typeof isSafeResultUrl !== 'function' || isSafeResultUrl(c.url); });
		});
	}
	// app.js renderResultClips() draws into elements.resultClipGrid: point it at a group's grid for one call
	function renderInto(target, clips) {
		var els = E();
		if (typeof renderResultClips !== 'function' || !els) return;
		var saved = els.resultClipGrid;
		els.resultClipGrid = target;
		try { renderResultClips(clips); } finally { els.resultClipGrid = saved; }
	}

	function group(kid, isNew) {
		var m = kid.more || {}, st = String(kid.status || '').toLowerCase();
		var g = el('section', 'mc-group' + (isNew ? ' is-new' : ''));
		g.setAttribute('data-job', kid.id);
		var head = el('div', 'mc-ghead');
		head.appendChild(el('h3', 'mc-gname', 'Ещё клипы #' + (m.index || '')));
		head.appendChild(el('span', 'mc-gmeta', st === 'completed' ? clipsWord(Number(kid.clip_count || 0)) : statusText(st)));
		g.appendChild(head);
		if (m.notice) g.appendChild(el('p', 'mc-note', m.notice));
		if (st === 'completed') {
			var grid = el('div', 'result-clip-grid');
			g.appendChild(grid);
			clipsOf(kid.id).then(function (cl) { grid.dataset.count = String(cl.length); renderInto(grid, cl); }).catch(function () {});
		} else if (st === 'failed' || st === 'cancelled') {
			g.appendChild(el('p', 'mc-note', kid.error || 'Не получилось. Обработка возвращена.'));
		} else {
			var bar = el('div', 'mc-bar'), fill = el('i');
			fill.style.width = (STEP[st] || 10) + '%';
			bar.appendChild(fill); g.appendChild(bar);
			track(kid.id, function (job) {
				head.lastChild.textContent = statusText(String(job.status || '').toLowerCase());
				fill.style.width = (STEP[String(job.status || '').toLowerCase()] || 10) + '%';
			}, function () { if (typeof window.SonyaMore.onResult === 'function' && current) onResult(current); });
		}
		return g;
	}

	var tracks = {};
	function track(jobId, onTick, onDone) {
		if (tracks[jobId]) return;
		tracks[jobId] = 1;
		(function tick() {
			req('/generation/jobs/' + encodeURIComponent(jobId)).then(function (r) {
				var j = r.data || {};
				if (r.res.ok) onTick(j);
				if (r.res.ok && TERMINAL[String(j.status || '').toLowerCase()]) { delete tracks[jobId]; if (onDone) onDone(j); return; }
				setTimeout(tick, r.res.ok ? 6000 : 12000);
			}).catch(function () { setTimeout(tick, 15000); });
		})();
	}

	/* Result page: the video's first cut stays the main grid, every «Ещё клипы #N» is its own group below it,
	   then the box for the next one. Called by app.js showRealResult(result, job). */
	var current = null;
	function onResult(job) {
		if (!job || !job.id) return;
		current = job;
		var anchor = document.getElementById('result-actions');
		if (!anchor) return;
		var old = document.getElementById('mc-result');
		if (old) old.remove();
		var m = job.more;
		if (!m) return;                 // API without «more» or switched off: the page stays as before
		var root = m.root_job_id || job.id, isChild = root !== job.id;
		var els = E();
		var host = themed(el('div', 'mc-result'));
		host.id = 'mc-result';
		anchor.parentNode.insertBefore(host, anchor.nextSibling);
		if (isChild) {
			if (els && els.resultHeadline) els.resultHeadline.textContent = 'Ещё клипы #' + (m.index || '') + ': ' + clipsWord(Number(job.clip_count || 0));
			if (els && els.resultSub) els.resultSub.textContent = m.notice || 'Новые моменты из того же видео · ниже все клипы этого видео';
			clipsOf(root).then(function (cl) {
				if (cl.length && els && els.resultClipGrid) { els.resultClipGrid.dataset.count = String(cl.length); renderInto(els.resultClipGrid, cl); }
			}).catch(function () {});
		} else if (m.notice && els && els.resultSub) {
			els.resultSub.textContent = m.notice;
		}
		family(root).then(function (kids) {
			if (!document.body.contains(host)) return;
			var groups = el('div', 'mc-groups');
			kids.forEach(function (k) { groups.appendChild(group(k, k.id === job.id)); });
			if (kids.length) host.appendChild(groups);
			var b = box(job, function (created) {
				if (typeof showPage === 'function') showPage('processing');
				if (typeof window.sonyaPollJob === 'function') window.sonyaPollJob(created.job_id);
			});
			if (b) host.appendChild(b);
			if (isChild) {
				var mine = groups.querySelector('[data-job="' + job.id + '"]');
				if (mine && mine.scrollIntoView) setTimeout(function () { mine.scrollIntoView({ behavior: 'smooth', block: 'start' }); }, 250);
			}
		}).catch(function () {
			var b = box(job, function (created) {
				if (typeof showPage === 'function') showPage('processing');
				if (typeof window.sonyaPollJob === 'function') window.sonyaPollJob(created.job_id);
			});
			if (b) host.appendChild(b);
		});
	}

	window.SonyaMore = { box: box, onResult: onResult, family: family, clipsOf: clipsOf, track: track,
		priceText: priceText, statusText: statusText, step: STEP, clipsWord: clipsWord };
})();
