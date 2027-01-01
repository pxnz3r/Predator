// The hunt: a quiet shop that times every page, then the story of what the Decision Tree saw.
// Python judges the visit. This page only counts seconds, asks, and tells the answer.
(function () {
  'use strict';

  const { still } = window.InkEyeTools;
  const query = new URLSearchParams(location.search);
  const demo = query.get('demo');
  const $ = (id) => document.getElementById(id);
  const shop = $('shop'), lineup = $('lineup'), hunt = $('hunt'), scene = $('scene'), note = $('note'), holder = $('eye');
  const grain = new window.Grain($('grain'));
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  // Builds an element. Text always goes in as text, never as markup.
  function make(tag, props, ...children) {
    const element = document.createElement(tag);
    for (const [name, value] of Object.entries(props || {})) {
      if (name.startsWith('on')) element.addEventListener(name.slice(2), value);
      else if (value !== undefined && value !== false) element.setAttribute(name, value === true ? '' : value);
    }
    element.append(...children.filter((child) => child !== null && child !== undefined));
    return element;
  }

  // ---- Talking to Streamlit.
  const send = (type, data) => window.parent.postMessage({ isStreamlitMessage: true, type, ...data }, '*');
  const newId = () => Math.random().toString(36).slice(2, 10);
  const tell = (value) => {
    if (window.parent !== window) send('streamlit:setComponentValue', { value, dataType: 'json' });
  };

  // The app with the charts, the predictor and the model comparison.
  const openAnalysis = () => tell({ action: 'evidence', id: newId() });

  window.addEventListener('message', (event) => {
    if (event.source !== window.parent || !event.data || event.data.type !== 'streamlit:render') return;
    const result = event.data.args && event.data.args.result;
    if (result && asked && result.id === asked) arrived(result);
  });

  // ---- The visit. Only time with the page in view counts.
  let visits = [], since = 0, asked = null, story = null;
  let hunted = false;
  try { hunted = sessionStorage.getItem('hunted') === 'yes'; } catch { /* private mode: every hunt is the first */ }

  function count() {
    const now = performance.now();
    if (since && visits.length) visits[visits.length - 1].seconds += (now - since) / 1000;
    since = document.hidden ? 0 : now;
  }
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      const now = performance.now();
      if (since && visits.length) visits[visits.length - 1].seconds += (now - since) / 1000;
      since = 0;
    } else since = performance.now();
  });

  // ---- The shop.
  const GOODS = {
    lamp: { name: 'Lamp', price: 180, size: 1.02, text: 'A dome of white steel on a slim foot. It lights the table and leaves the room alone.' },
    chair: { name: 'Chair', price: 320, size: 1.12, text: 'A ladder back in pale ash. Four legs, three slats, no screws.' },
    jug: { name: 'Jug', price: 45, size: 0.88, text: 'Thrown by hand and glazed once. It pours without dripping.' },
    knife: { name: 'Knife', price: 95, size: 0.92, text: 'Carbon steel with a black oak handle. Keep it dry and it stays sharp.' },
    candle: { name: 'Candle', price: 18, size: 0.86, text: 'Plain beeswax in a pewter dish. Nine hours, more or less.' },
    pear: { name: 'Pear', price: 2, size: 0.7, text: 'One pear. Ready to eat on Thursday.' },
  };
  const names = Object.keys(GOODS);
  const pounds = (amount) => '£' + amount;
  let cart = [];
  let focusNext = false;

  const link = (page, label, props) => make('a', { href: '#' + page, onclick: (event) => { event.preventDefault(); focusNext = event.detail === 0; go(page); }, ...props }, label);
  const thing = (name, props) => make('span', { 'data-obj': name, 'data-size': GOODS[name].size, 'aria-hidden': 'true', ...props });

  const PAGES = {
    home: () => make('main', { class: 'page front' },
      make('h1', {}, 'Still Life'),
      make('div', { class: 'table' }, ...names.map((name) => {
        const item = link(name, '');
        item.append(thing(name), GOODS[name].name);
        return item;
      }))),
    delivery: () => plain('Delivery and returns', 'Orders leave us in two days and are free over £50.', 'Send anything back within thirty days. Except the pear.'),
    about: () => plain('Six things, made well', 'We sell a lamp, a chair, a jug, a knife, a candle and a pear.', 'When we find a seventh we will let you know.'),
    account: () => plain('You are not signed in', 'You do not need an account to buy something here.'),
    cart: () => make('main', { class: 'page cart' },
      make('h1', {}, cart.length ? 'Your cart' : 'Your cart is empty'),
      cart.length ? make('ul', {}, ...cart.map((name) => make('li', {},
        thing(name, { 'data-size': 0.95 }), link(name, GOODS[name].name),
        make('button', { type: 'button', 'aria-label': 'Remove ' + GOODS[name].name, onclick: () => { cart = cart.filter((one) => one !== name); show('cart'); } }, 'Remove'),
        make('span', {}, pounds(GOODS[name].price))))) : null,
      cart.length ? make('div', { class: 'total' }, 'Total ' + pounds(cart.reduce((sum, name) => sum + GOODS[name].price, 0)),
        make('button', { class: 'solid', type: 'button', onclick: leave }, 'Checkout')) : null),
  };

  function plain(title, ...lines) {
    return make('main', { class: 'page plain' }, make('h1', {}, title), ...lines.map((line) => make('p', {}, line)));
  }

  function product(name) {
    const { name: title, price, text } = GOODS[name];
    const at = names.indexOf(name), before = names[(at + 5) % 6], after = names[(at + 1) % 6];
    const has = cart.includes(name);
    return make('main', { class: 'page one' },
      make('div', {}, make('h1', {}, title), make('p', {}, text),
        make('div', { class: 'buy' }, pounds(price), make('button', { class: 'solid', type: 'button', onclick: () => {
          if (has) { go('cart'); return; }
          cart.push(name);
          show(name);
          shop.querySelector('.solid').focus({ preventScroll: true });
        } }, has ? 'In your cart' : 'Add to cart')),
        make('div', { class: 'others' }, link(before, GOODS[before].name), link(after, GOODS[after].name))),
      thing(name, { 'data-size': GOODS[name].size * 0.94 + 0.04 }));
  }

  function show(page) {
    const current = (name) => (name === page ? { 'aria-current': 'page' } : {});
    shop.replaceChildren(
      make('header', { class: 'top' }, link('home', 'Still Life', { class: 'home' }),
        make('nav', { 'aria-label': 'Shop' },
          link('delivery', 'Delivery and returns', current('delivery')), link('about', 'About', current('about')), link('account', 'Account', current('account')),
          link('cart', cart.length ? 'Cart (' + cart.length + ')' : 'Cart', current('cart')),
          make('button', { type: 'button', onclick: leave }, 'Leave shop'),
          make('button', { type: 'button', onclick: openAnalysis }, 'Full analysis'))),
      GOODS[page] ? product(page) : PAGES[page]());
    shop.scrollTop = 0;
    if (focusNext) { const title = shop.querySelector('h1'); title.tabIndex = -1; title.style.outline = 'none'; title.focus({ preventScroll: true }); focusNext = false; }
    if (GOODS[page]) { grain.prepare([page]); grain.first(page); }
    grain.settle();
  }

  function go(page) {
    count();
    const last = visits[visits.length - 1];
    if (!last || (last.page !== page && visits.length < 200)) visits.push({ page, seconds: 0 });
    show(page);
  }

  function openShop() {
    visits = [];
    cart = [];
    story = null;
    asked = null;
    turn += 1;
    clearTimeout(timer);
    dropPack();
    document.body.classList.remove('dark');
    document.title = 'Still Life';
    hunt.hidden = true;
    lineup.replaceChildren();
    shop.classList.remove('gone');
    shop.inert = false;
    since = document.hidden ? 0 : performance.now();
    grain.clear();
    grain.prepare(names);
    go('home');
  }

  // ---- The turn from shop to hunt.
  let eye = null, turn = 0, patience = 0, stirring = 0, arrive = null;

  function ask() {
    asked = newId();
    const value = { action: 'judge', id: asked, returning: hunted, visits: visits.map(({ page, seconds }) => ({ page, seconds: Math.round(Math.min(seconds, 3600) * 10) / 10 })) };
    tell(value);
    if (demo && !query.has('silent')) setTimeout(() => asked === value.id && arrived({ ...sample(), id: value.id }), 700);
    clearTimeout(patience);
    patience = setTimeout(() => {
      if (story || !asked) return;
      scene.replaceChildren(make('div', { class: 'beat watch' }, make('p', { class: 'small' }, 'No answer came back.'),
        make('button', { type: 'button', onclick: () => { scene.replaceChildren(); ask(); } }, 'Try again')));
    }, 8000);
  }

  function arrived(result) {
    if (story) return;
    clearTimeout(patience);
    story = result;
    if (arrive) arrive();
  }

  function newEye() {
    if (eye) eye.dispose();
    eye = new window.InkEye('#D7193F');
    holder.replaceChildren(eye.element);
  }

  async function leave() {
    if (shop.inert) return;
    count();
    since = 0;
    shop.inert = true;
    const mine = ++turn;
    const seen = names.filter((name) => visits.some((visit) => visit.page === name));
    const judged = new Promise((resolve) => { arrive = resolve; });
    ask();
    try { sessionStorage.setItem('hunted', 'yes'); } catch { /* fine without it */ }

    // What they looked at stands alone for a moment.
    shop.classList.add('gone');
    lineup.replaceChildren(...(seen.length ? seen : names).map((name) => thing(name)));
    shop.replaceChildren(...shop.childNodes);
    for (const spot of shop.querySelectorAll('[data-obj]')) spot.removeAttribute('data-obj');
    grain.settle();
    enterDark('wide');
    holder.style.opacity = 0;
    await wait(still() ? 300 : 1500);
    if (mine !== turn) return;
    document.body.classList.add('dark');
    document.title = 'I see you';
    await new Promise((resolve) => grain.gather(holder, resolve));
    if (mine !== turn) return;
    lineup.replaceChildren();
    holder.style.opacity = '';
    clearInterval(stirring);
    stirring = setInterval(() => eye.stir(), 1300);
    eye.stir();
    await Promise.all([judged, wait(still() ? 0 : 900)]);
    clearInterval(stirring);
    if (mine !== turn) return;
    hunted = true;
    begin(0);
  }

  function enterDark(at) {
    hunt.hidden = false;
    holder.dataset.at = at;
    scene.replaceChildren();
    $('ways').hidden = true;
    newEye();
    eye.show('5'.repeat(60));
  }

  // ---- The story, one beat at a time.
  const LABELS = { home: 'The front page', delivery: 'Delivery and returns', about: 'About', account: 'Your account', cart: 'The cart' };
  const label = (page) => LABELS[page] || (GOODS[page] ? 'The ' + page : page);
  const seconds = (value) => { const whole = Math.max(1, Math.round(value)); return whole + (whole === 1 ? ' second' : ' seconds'); };
  // A probability never rounds across the line between caught and missed.
  const percent = (value) => { const whole = Math.round(value * 100); return (whole === 50 && value < 0.5 ? 49 : whole); };

  let beats = [], beat = -1, timer = 0, held = query.has('hold'), shown = 0, counting = 0;

  function begin(at) {
    eye.show(story.iris);
    const replay = story.replay || [], path = story.path || [];
    const pace = Math.max(260, Math.min(2500, 26000 / Math.max(1, replay.length)));
    beats = [
      { scene: 'reveal', time: 5200, draw: drawReveal },
      ...replay.map((step, i) => ({ scene: 'replay', time: pace + (i === replay.length - 1 ? 1200 : 0), draw: () => drawReplay(i) })),
      ...path.map((step, i) => ({ scene: 'path', time: 5200, draw: () => drawPath(i) })),
      { scene: 'verdict', time: 6000, draw: drawVerdict },
      { scene: 'clues', time: 7500, draw: drawClues },
      { scene: 'escape', time: 7500, draw: drawEscape },
      { scene: 'pack', time: 0, draw: drawPack },
    ];
    $('ways').hidden = false;
    turnTo(at);
  }

  function turnTo(at) {
    if (at < 0 || at >= beats.length || at === beat && scene.childElementCount) return;
    const from = beats[beat], to = beats[at];
    beat = at;
    clearTimeout(timer);
    dropPack();
    $('back').disabled = at === 0;
    $('back').style.visibility = at === 0 ? 'hidden' : '';
    $('next').hidden = $('skip').hidden = $('analysis').hidden = at === beats.length - 1;
    if (to.scene !== 'path' && to.scene !== 'verdict' && to.scene !== 'replay') route.stop();
    to.draw(from && from.scene === to.scene);
    grain.settle();
    schedule();
  }

  function schedule() {
    clearTimeout(timer);
    if (!held && !note.open && !document.hidden && beats[beat] && beats[beat].time) timer = setTimeout(() => turnTo(beat + 1), beats[beat].time);
  }
  document.addEventListener('visibilitychange', () => { if (!hunt.hidden) schedule(); });

  // The eye moves only while it is shut.
  function moveEye(at, open) {
    if (holder.dataset.at === at) {
      if (open !== eye.goal.open) eye.open(open); else eye.blink();
      return;
    }
    eye.shut();
    const mine = beat;
    setTimeout(() => {
      holder.dataset.at = at;
      if (mine === beat || beats[beat] && beats[beat].scene === beats[mine].scene) eye.open(open);
    }, still() ? 0 : 200);
  }

  // Counts from the number on screen to the next one.
  function countTo(element, value) {
    cancelAnimationFrame(counting);
    const from = shown, start = performance.now(), goal = percent(value);
    shown = goal;
    if (still() || from === goal) { element.textContent = goal + '%'; return; }
    const tick = (now) => {
      const k = Math.min(1, Math.max(0, now - start) / 700), eased = 1 - (1 - k) ** 3;
      element.textContent = Math.round(from + (goal - from) * eased) + '%';
      if (k < 1) counting = requestAnimationFrame(tick);
    };
    tick(start);
  }

  const words = (element, text) => { if (element.textContent !== text) element.textContent = text; };

  function drawReveal() {
    moveEye('wide', 1);
    eye.feel(story.probability);
    shown = 0;
    scene.replaceChildren(make('div', { class: 'beat watch' }, make('h1', {}, 'I have been watching you for ' + seconds(story.seconds) + '.')));
  }

  function drawReplay(i) {
    const step = story.replay[i], last = i ? story.replay[i - 1].probability : step.probability;
    let box = scene.querySelector('.replay');
    if (!box) {
      box = make('div', { class: 'beat replay' }, make('p', { class: 'number' }), make('div', { class: 'words' }, make('p', { class: 'say' }), make('p', { class: 'small' })));
      scene.replaceChildren(box);
      moveEye('corner', 1);
    } else if (still()) eye.wake();
    for (const old of box.querySelectorAll('[data-obj]')) old.remove();
    if (GOODS[step.page]) box.append(thing(step.page, { 'data-mood': 'bright' }));
    const change = step.probability - last;
    countTo(box.querySelector('.number'), step.probability);
    words(box.querySelector('.say'), label(step.page) + '. ' + seconds(step.seconds) + '.');
    words(box.querySelector('.small'), i === 0 ? 'I started counting.' : change >= 0.04 ? 'You came closer.' : change <= -0.04 ? 'You pulled away.' : 'I waited.');
    eye.feel(step.probability);
    route.trace(story.replay.map((one) => one.probability), i);
  }

  function pathBox(kind) {
    const box = make('div', { class: 'beat path' + (kind ? ' ' + kind : '') });
    scene.replaceChildren(box);
    moveEye('corner', 1);
    return box;
  }

  function drawPath(i) {
    const step = story.path[i];
    let box = scene.querySelector('.path:not(.verdict)');
    if (!box) {
      box = pathBox();
      box.append(make('div', { class: 'question' }, make('h1', { class: 'say' }), make('p', { class: 'small' })), make('p', { class: 'number' }));
    } else eye.blink();
    const number = box.querySelector('.number');
    words(box.querySelector('.say'), step.question);
    words(box.querySelector('.small'), step.detail + '.');
    shown = percent(step.before);
    number.textContent = shown + '%';
    route.walk(story.path, i, false);
    const mine = beat;
    setTimeout(() => { if (mine === beat) { countTo(number, step.after); eye.feel(step.after); } }, still() ? 0 : 1300);
  }

  function drawVerdict() {
    const box = pathBox('verdict');
    const number = make('p', { class: 'number' });
    box.append(make('h1', { class: 'say' }, story.caught ? 'You were going to buy.' : 'You were only looking.'), number);
    countTo(number, story.probability);
    eye.feel(story.probability);
    route.walk(story.path || [], (story.path || []).length, true);
  }

  function drawClues() {
    moveEye('corner', 1);
    const list = (story.clues || []).map((clue, i) => {
      const points = Math.round(clue.change * 100);
      return make('li', { class: points < 0 ? 'away' : undefined, style: 'animation-delay:' + (500 + i * 900) + 'ms' },
        make('b', {}, (points > 0 ? '+' : points < 0 ? '\u2212' : '') + Math.abs(points)), make('span', {}, clue.text));
    });
    scene.replaceChildren(make('div', { class: 'beat clues' }, make('h1', {}, 'What gave you away'), make('ul', {}, ...list)));
  }

  function drawEscape() {
    const { escape, caught } = story;
    // One change shuts the eye that caught you, or opens the one that let you go.
    moveEye('side', escape ? (caught ? 1 : 0.3) : 1);
    const number = make('p', { class: 'number' });
    scene.replaceChildren(make('div', { class: 'beat escape' },
      make('h1', { class: 'say' }, escape ? escape.text : 'No single change would have flipped this.'), number));
    shown = percent(story.probability);
    number.textContent = shown + '%';
    eye.feel(story.probability);
    if (!escape) return;
    const mine = beat;
    setTimeout(() => {
      if (mine !== beat) return;
      countTo(number, escape.probability);
      eye.feel(escape.probability);
      if (caught) eye.shut(); else eye.open(1);
    }, still() ? 0 : 1900);
  }

  // Five eyes on one visit. The ones that caught it are open.
  const COLORS = [['XGBoost', '#A98AEB'], ['Naive', '#1FA574'], ['KNN (under', '#F08DB8'], ['KNN', '#4A8FE7'], ['Decision', '#F0325A']];
  let pack = [];

  function dropPack() {
    for (const one of pack) one.dispose();
    pack = [];
  }

  function drawPack() {
    moveEye('none', 0);
    const caught = story.pack.filter((one) => one.caught).length;
    const many = ['None', 'One', 'Two', 'Three', 'Four', 'Five'][caught];
    const items = story.pack.map((one, i) => {
      const color = (COLORS.find(([start]) => one.name.startsWith(start)) || COLORS[4])[1];
      const its = new window.InkEye(color);
      pack.push(its);
      const value = make('b', {}, percent(one.probability) + '%');
      value.style.color = color;
      setTimeout(() => {
        if (!pack.includes(its)) return;
        its.show(story.iris);
        its.feel(one.probability);
        if (one.caught) its.open(0.62 + 0.38 * one.probability);
      }, still() ? 0 : 350 + i * 260);
      return make('li', {}, its.element, value, make('p', {}, one.name), make('p', {}, one.caught ? 'Caught' : 'Missed'));
    });
    scene.replaceChildren(make('div', { class: 'beat pack' },
      make('h1', {}, caught === 5 ? 'The whole pack saw you' : caught === 0 ? 'The whole pack let you go' : many + ' of five saw you'),
      make('ul', {}, ...items),
      make('div', { class: 'exits' },
        make('button', { class: 'solid', type: 'button', onclick: openShop }, 'Go again'),
        make('button', { type: 'button', onclick: openAnalysis }, 'Full analysis'))));
    for (const its of pack) its.show(story.iris);
  }

  // ---- The route and the trace: thin lines, with grain where the visit went.
  const route = (function () {
    const canvas = $('route'), pen = canvas.getContext('2d');
    let job = null, frame = 0, view = null, last = 0;
    // The same scatter every frame, so the grain stays put while the camera moves.
    const noise = new Float32Array(4096).map(() => Math.random());
    const round = (at) => noise[at & 4095];
    const spread = (at) => (round(at) + round(at + 977) + round(at + 2011) - 1.5) * 0.9;
    const clamp = (value) => Math.min(1, Math.max(0, value));
    const soft = (value) => { const t = clamp(value); return t * t * (3 - 2 * t); };

    function curve(a, b, t) {
      const s = t * t * (3 - 2 * t);
      return [a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * (t * 0.75 + s * 0.25)];
    }

    function line(a, b, until, alpha, bent) {
      pen.beginPath();
      for (let i = 0; i <= 40; i += 1) {
        const at = i / 40 * until, [x, y] = bent ? curve(a, b, at) : [a[0] + (b[0] - a[0]) * at, a[1] + (b[1] - a[1]) * at];
        if (i) pen.lineTo(x, y); else pen.moveTo(x, y);
      }
      pen.strokeStyle = 'rgba(255,250,250,' + alpha + ')';
      pen.lineWidth = 1;
      pen.stroke();
    }

    function burn(a, b, until, seed, bent, thick, time) {
      const long = Math.hypot(b[0] - a[0], b[1] - a[1]), grains = Math.round(long * thick * 0.42);
      pen.fillStyle = '#E0244B';
      for (let i = 0; i < grains; i += 1) {
        const t = round(seed * 131 + i * 7);
        if (t > until) continue;
        const [x, y] = bent ? curve(a, b, t) : [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        const drift = time * (0.4 + round(i + 55)) + i, head = until < 1 ? Math.max(0, 1 - (until - t) * 7) : 0;
        const far = spread(seed * 57 + i * 3), wide = thick * (1 + head * 1.6), size = 0.8 + round(i * 5 + 3) * 0.9;
        pen.globalAlpha = 0.45 + 0.55 * round(i * 11);
        pen.fillRect(x + far * wide + Math.cos(drift) * 1.2, y + spread(seed * 91 + i * 5) * wide + Math.sin(drift) * 1.2, size, size);
      }
      pen.globalAlpha = 1;
    }

    function write(text, x, y, color, align) {
      pen.fillStyle = color;
      pen.textAlign = align || 'center';
      pen.fillText(text, x, y);
    }

    function draw(now) {
      frame = 0;
      if (!job || hunt.hidden) { pen.clearRect(0, 0, canvas.width, canvas.height); return; }
      const ratio = Math.min(devicePixelRatio || 1, 2), wide = innerWidth, high = innerHeight, calm = still(), narrow = wide <= 760;
      if (canvas.width !== Math.round(wide * ratio) || canvas.height !== Math.round(high * ratio)) { canvas.width = Math.round(wide * ratio); canvas.height = Math.round(high * ratio); }
      pen.setTransform(ratio, 0, 0, ratio, 0, 0);
      pen.clearRect(0, 0, wide, high);
      const step = Math.min(0.05, Math.max(0, now - last) / 1000), time = calm ? 0 : now / 1000;
      last = now;
      const age = calm ? 99 : (now - job.start) / 1000;
      const style = getComputedStyle(document.body), face = style.fontFamily, display = style.getPropertyValue('--display');

      if (job.kind === 'trace') {
        const { values, at } = job, edge = Math.min(88, wide * 0.05);
        // The label sits at the end of the dotted line, and the trace stops before it
        const note = narrow ? ['Caught', 'above 50%'] : ['Caught above 50%'];
        pen.font = '400 15px ' + face;
        const left = edge, right = wide - edge - Math.max(...note.map((text) => pen.measureText(text).width)) - 20, top = high * (narrow ? 0.76 : 0.78), low = high * 0.91;
        const place = (i) => [values.length < 2 ? left : left + (right - left) * i / (values.length - 1), low - (low - top) * values[i]];
        const middle = low - (low - top) * 0.5;
        pen.setLineDash([1, 6]);
        line([left, middle], [right, middle], 1, 0.5);
        pen.setLineDash([]);
        note.forEach((text, i) => write(text, wide - edge, middle + 5 + (i - (note.length - 1) / 2) * 20, '#BCA9B1', 'right'));
        for (let i = 1; i <= at; i += 1) {
          const until = i === at ? soft(age / 0.6) : 1;
          line(place(i - 1), place(i), until, 0.4);
          burn(place(i - 1), place(i), until, i, false, 4.5, time);
        }
        const here = place(at), was = at ? place(at - 1) : here, k = at ? soft(age / 0.6) : 1;
        const spot = [was[0] + (here[0] - was[0]) * k, was[1] + (here[1] - was[1]) * k];
        burn([spot[0] - 3, spot[1]], [spot[0] + 3, spot[1]], 1, 9, false, 60 / 6, time);
        knot(spot, 5);
      } else {
        const { path, at, whole } = job;
        const down = high * (narrow ? 0.22 : 0.4), across = wide * (narrow ? 0.2 : 0.115);
        const nodes = [[0, 0]], sides = [];
        path.forEach((one, i) => {
          const side = one.answer === 'Yes' ? 1 : one.answer === 'No' ? -1 : i % 2 ? 1 : -1;
          sides.push(side);
          nodes.push([nodes[i][0] + side * across, nodes[i][1] + down]);
        });
        const xs = nodes.flatMap(([x], i) => (i < path.length ? [x - across, x + across] : [x]));
        const boxWide = Math.max(...xs) - Math.min(...xs), boxHigh = down * Math.max(1, path.length);
        const room = narrow ? { x: wide / 2, w: wide * 0.8, y: high * 0.13, h: high * 0.33 } : { x: wide * 0.755, w: wide * 0.36, y: high * 0.13, h: high * 0.7 };
        const zoom = whole ? Math.min(1, room.w / boxWide, room.h / boxHigh) : 1;
        const goal = whole
          ? { zoom, x: room.x - (Math.max(...xs) + Math.min(...xs)) / 2 * zoom, y: room.y + (room.h - boxHigh * zoom) / 2 }
          : { zoom: 1, x: (narrow ? wide * 0.5 : wide * 0.745) - nodes[at][0], y: high * (narrow ? 0.17 : 0.3) - nodes[at][1] };
        const pull = calm || !view ? 1 : 1 - Math.exp(-(whole ? 2.6 : 3.4) * step);
        view = view || { ...goal };
        for (const key of ['zoom', 'x', 'y']) view[key] += (goal[key] - view[key]) * pull;
        const put = ([x, y]) => [x * view.zoom + view.x, y * view.zoom + view.y];
        const thick = Math.max(3.2, 7 * view.zoom);
        pen.font = '500 ' + (narrow ? 22 : 30) + 'px ' + display;
        // The way in, from above the first question.
        line(put([0, -down * 3]), put([0, 0]), 1, whole ? 0 : 0.3);
        if (!whole || view.zoom > 0.98) burn(put([0, -down * 1.2]), put([0, 0]), 1, 40, false, thick, time);
        for (let i = 0; i <= Math.min(at, path.length - 1); i += 1) {
          const now_ = i === at, a = put(nodes[i]), b = put(nodes[i + 1]), lost = put([nodes[i][0] - sides[i] * across, nodes[i + 1][1]]);
          const grow = now_ ? soft((age - 0.35) / 0.8) : 1, taken = now_ ? soft((age - 1.3) / 1.1) : 1, fade = now_ ? soft((age - 1.4) / 0.9) : 1;
          line(a, lost, grow, 0.62 - 0.44 * fade, true);
          line(a, b, grow, 0.62 - 0.2 * fade, true);
          if (taken > 0) burn(a, b, taken, i + 1, true, thick, time);
          knot(a, 4);
          if (!whole && (now_ || i === at - 1)) {
            const near = now_ ? grow : 1 - soft(age / 0.4), lift = narrow ? 24 : 36;
            pen.globalAlpha = near * (1 - 0.62 * fade);
            write(path[i].other_answer, lost[0], lost[1] + lift, '#FFFAFA');
            pen.globalAlpha = near;
            write(path[i].answer, b[0], b[1] + lift, fade > 0.5 && now_ ? '#FF4A70' : '#FFFAFA');
            pen.globalAlpha = 1;
          }
        }
        if (whole && path.length) {
          const end = put(nodes[path.length]);
          burn([end[0] - 4, end[1]], [end[0] + 4, end[1]], 1, 77, false, 26, time);
          for (let extra = 0; extra < 6; extra += 1) burn([end[0] - 6, end[1]], [end[0] + 6, end[1]], 1, 80 + extra, false, 17, time);
          knot(end, 5);
        }
      }
      if (!calm) frame = requestAnimationFrame(draw);
    }

    function knot([x, y], size) {
      pen.fillStyle = '#FFFAFA';
      pen.beginPath();
      pen.arc(x, y, size, 0, Math.PI * 2);
      pen.fill();
    }

    function start(next) {
      if (job && job.kind !== next.kind) view = null;
      job = { ...next, start: performance.now() };
      if (!frame) { last = performance.now(); frame = requestAnimationFrame(draw); }
    }
    window.addEventListener('resize', () => { if (job) { if (job.kind === 'walk') view = null; if (!frame) frame = requestAnimationFrame(draw); } });

    return {
      trace: (values, at) => start({ kind: 'trace', values, at }),
      walk: (path, at, whole) => start({ kind: 'walk', path, at, whole }),
      stop: () => { job = null; view = null; if (!frame) frame = requestAnimationFrame(draw); },
    };
  })();

  // ---- Moving through the story.
  const forward = () => { held = query.has('hold'); turnTo(beat + 1); };
  const backward = () => { held = true; turnTo(beat - 1); }; // going back stops the clock until they go forward again
  $('next').addEventListener('click', forward);
  $('back').addEventListener('click', backward);
  $('skip').addEventListener('click', () => turnTo(beats.length - 1));
  $('analysis').addEventListener('click', openAnalysis);
  $('how').addEventListener('click', () => { note.showModal(); schedule(); });
  note.addEventListener('close', schedule);
  hunt.addEventListener('click', (event) => { if (story && beats.length && !event.target.closest('button')) forward(); });
  window.addEventListener('keydown', (event) => {
    if (hunt.hidden || note.open || !story || !beats.length || event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.key === ' ' && event.target.closest && event.target.closest('button')) return;
    if (event.key === ' ' || event.key === 'ArrowRight') { event.preventDefault(); if (!event.repeat) forward(); }
    if (event.key === 'ArrowLeft') { event.preventDefault(); if (!event.repeat) backward(); }
  });

  // ---- Built-in visits, used only with ?demo=
  function sample() {
    return SAMPLES[demo] || SAMPLES.caught;
  }

  const SAMPLES = {
    caught: { "id": "caught", "seconds": 26.3, "probability": 0.7592, "caught": true, "replay": [{ "page": "home", "seconds": 6.2, "probability": 0.4474 }, { "page": "lamp", "seconds": 11.0, "probability": 0.1899 }, { "page": "chair", "seconds": 5.0, "probability": 0.1899 }, { "page": "cart", "seconds": 4.1, "probability": 0.7592 }], "path": [{ "feature": "PageValues", "question": "Were the pages you opened worth any money?", "detail": "PageValues is 10.00, which is > 0.05", "answer": "Yes", "other_answer": "No", "before": 0.5, "after": 0.8768 }, { "feature": "BounceRates", "question": "Do people often leave at once from your pages (bounce rate above 0.0001)?", "detail": "BounceRates is 0.01, which is > 0.00", "answer": "Yes", "other_answer": "No", "before": 0.8768, "after": 0.8054 }, { "feature": "Month", "question": "Is it November?", "detail": "Month is not Nov", "answer": "No", "other_answer": "Yes", "before": 0.8054, "after": 0.7497 }, { "feature": "PageValues", "question": "Was your average page value above 8.53?", "detail": "PageValues is 10.00, which is > 8.53", "answer": "Yes", "other_answer": "No", "before": 0.7497, "after": 0.814 }, { "feature": "ProductRelated", "question": "Did you open object or cart pages more than 31 times?", "detail": "ProductRelated is 3.00, which is <= 31.50", "answer": "No", "other_answer": "Yes", "before": 0.814, "after": 0.8826 }, { "feature": "Month", "question": "Is it December?", "detail": "Month is Dec", "answer": "Yes", "other_answer": "No", "before": 0.8826, "after": 0.7592 }], "clues": [{ "text": "You opened pages that usually lead to a sale", "change": 0.3768 }, { "text": "You came in December", "change": -0.1235 }, { "text": "Your pages are ones people often leave at once", "change": -0.0714 }], "escape": { "text": "Never open the cart and you would have escaped.", "probability": 0.1899 }, "pack": [{ "name": "Decision Tree", "probability": 0.7592, "caught": true }, { "name": "KNN", "probability": 0.0, "caught": false }, { "name": "KNN (undersampled)", "probability": 0.4794, "caught": false }, { "name": "Naive Bayes (baseline)", "probability": 1.0, "caught": true }, { "name": "XGBoost (benchmark)", "probability": 0.8255, "caught": true }], "iris": "480526313857333033234166276573461339447802144283743299960799" },
    missed: { "id": "not_caught", "seconds": 12.5, "probability": 0.4474, "caught": false, "replay": [{ "page": "home", "seconds": 5.0, "probability": 0.4474 }, { "page": "jug", "seconds": 4.0, "probability": 0.4474 }, { "page": "pear", "seconds": 3.5, "probability": 0.4474 }], "path": [{ "feature": "PageValues", "question": "Were the pages you opened worth any money?", "detail": "PageValues is 0.00, which is <= 0.05", "answer": "No", "other_answer": "Yes", "before": 0.5, "after": 0.1746 }, { "feature": "Month", "question": "Is it November?", "detail": "Month is not Nov", "answer": "No", "other_answer": "Yes", "before": 0.1746, "after": 0.0897 }, { "feature": "Month", "question": "Is it May?", "detail": "Month is not May", "answer": "No", "other_answer": "Yes", "before": 0.0897, "after": 0.134 }, { "feature": "Month", "question": "Is it March?", "detail": "Month is not Mar", "answer": "No", "other_answer": "Yes", "before": 0.134, "after": 0.1916 }, { "feature": "Administrative_Duration", "question": "Did you spend any time on the home or account page?", "detail": "Administrative_Duration is 50.00, which is > 1.00", "answer": "Yes", "other_answer": "No", "before": 0.1916, "after": 0.2895 }, { "feature": "ProductRelated_Duration", "question": "Did you spend more than 10.3 seconds on the objects and the cart?", "detail": "ProductRelated_Duration is 75.00, which is <= 103.47", "answer": "No", "other_answer": "Yes", "before": 0.2895, "after": 0.5532 }, { "feature": "Month", "question": "Is it September?", "detail": "Month is not Sep", "answer": "No", "other_answer": "Yes", "before": 0.5532, "after": 0.4474 }], "clues": [{ "text": "Nothing you opened usually leads to a sale", "change": -0.3254 }, { "text": "Did you spend more than 10.3 seconds on the objects and the cart? No.", "change": 0.2637 }, { "text": "It is not September", "change": -0.1058 }], "escape": { "text": "Open the cart for 5 seconds and I would have had you.", "probability": 0.7592 }, "pack": [{ "name": "Decision Tree", "probability": 0.4474, "caught": false }, { "name": "KNN", "probability": 0.0, "caught": false }, { "name": "KNN (undersampled)", "probability": 0.3197, "caught": false }, { "name": "Naive Bayes (baseline)", "probability": 1.0, "caught": true }, { "name": "XGBoost (benchmark)", "probability": 0.3605, "caught": false }], "iris": "341380791027568499816045972724693617613918280888096096257162" },
  };

  function openDemo(name) {
    const at = Math.max(0, Number(query.get('step')) || 0);
    if (name === 'product' || name === 'cart' || GOODS[name] || PAGES[name]) {
      if (name === 'cart') cart = ['lamp', 'pear'];
      go(name === 'product' ? 'jug' : name);
      return;
    }
    shop.classList.add('gone');
    shop.inert = true;
    grain.clear();
    shop.replaceChildren();
    document.body.classList.add('dark');
    enterDark('wide');
    story = sample();
    begin(0);
    const first = beats.findIndex((one) => one.scene === name);
    if (first > 0) turnTo(Math.min(beats.length - 1, first + at));
  }

  send('streamlit:componentReady', { apiVersion: 1 });
  send('streamlit:setFrameHeight', { height: Math.max(600, innerHeight) });
  openShop();
  if (demo && query.get('scene')) openDemo(query.get('scene'));
})();
