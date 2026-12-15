const fs = require('fs'), F = process.env.NOTES || 'notes.json';
const now = () => new Date().toISOString().replace(/\.\d+Z$/, 'Z');
let notes = []; try { notes = JSON.parse(fs.readFileSync(F, 'utf8')); } catch (e) { if (e.code !== 'ENOENT') throw e; }
const save = () => fs.writeFileSync(F, JSON.stringify(notes)), out = o => console.log(JSON.stringify(o));
const fail = m => { out({error: m}); process.exit(1); }, live = () => notes.filter(n => !n.deleted);
const get = id => live().find(n => String(n.id) === id) || fail('no note ' + id);
const [cmd, a, b] = process.argv.slice(2);
const change = (id, f) => { const n = get(id); f(n); save(); out(n); };
const cmds = {
  add() { const n = {id: notes.reduce((m, x) => Math.max(m, x.id), 0) + 1, text: a, created: now()}; notes.push(n); save(); out(n); },
  list() { const l = live(); [...l.filter(n => n.pinned), ...l.filter(n => !n.pinned)].forEach(out); },
  rm() { change(a, n => { n.deleted = now(); }); }, edit() { change(a, n => { n.text = b; n.updated = now(); }); },
  search() { live().filter(n => n.text.toLowerCase().includes(a.toLowerCase())).forEach(out); },
  pin() { change(a, n => { n.pinned = true; }); }, unpin() { change(a, n => { n.pinned = false; }); },
};
(cmds[cmd] || (() => fail('unknown command')))();
