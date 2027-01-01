// Minimal runtime for the static dashboard: data access, computed values, filters and redraws.
(function () {
  const raw = {};
  for (const [id, text] of Object.entries(window.DASH_CSV || {})) raw[id] = d3.csvParse(text);
  const calcs = {}, draws = {}, listeners = [];
  let params = {};
  const colors = [0, 1, 2, 3, 4, 5, 6, 7].map((i) => `var(--c${i})`);

  function data(id) {
    if (raw[id]) return { status: 'ok', data: raw[id], columns: raw[id].columns };
    const c = calcs[id];
    if (c) return { status: 'ok', data: c.fn(...c.inputs.map((i) => data(i).data)) };
    return { status: 'missing', data: [] };
  }

  function redraw() {
    listeners.forEach((f) => f());
    for (const [name, fn] of Object.entries(draws)) {
      document.querySelectorAll(`[data-draw="${name}"]`).forEach((el) => {
        try { fn(el); } catch (e) { console.error('Drawing failed:', name, e); }
      });
    }
  }

  let lastWidth = 0, timer = null;
  window.addEventListener('resize', () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (document.documentElement.clientWidth !== lastWidth) { lastWidth = document.documentElement.clientWidth; redraw(); }
    }, 150);
  });

  window.dash = {
    colors, data,
    calc: (id, def) => { calcs[id] = def; },
    draw: (name, fn) => { draws[name] = fn; },
    onData: (fn) => { listeners.push(fn); },
    params: () => ({ ...params }),
    setParams: (p) => {
      params = { ...params, ...p };
      for (const k of Object.keys(params)) if (params[k] == null) delete params[k];
      redraw();
    },
    resetParams: () => { params = {}; redraw(); },
    start: () => { lastWidth = document.documentElement.clientWidth; redraw(); },
  };
})();
