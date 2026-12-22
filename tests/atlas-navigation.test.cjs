const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const vm = require('node:vm');

test('药典点击与识别跳转分别解析同号的干姜和土木香', async () => {
  const js = readFileSync(require.resolve('../src/herbid/api/static/assets/app.js'), 'utf8');
  const items = [
    { herb_id: 'YD-01-005', name_zh: '干姜', alias_ids: ['YD-01-005', 'HB-01-0-050'] },
    { herb_id: 'YD-01-006', name_zh: '土木香', alias_ids: ['YD-01-006', 'YD-01-005'] },
  ];
  for (const order of [items, [...items].reverse()]) {
    const atlas = {};
    const ctx = {
      S: { atlas, cands: [] }, PART_TO_GROUP: {}, RISK: {},
      fetch: async () => ({ ok: true, json: () => ({ items: order }) }),
      $: () => ({}), esc: String, renderStats() {}, toast: assert.fail,
    };
    vm.runInNewContext(js.slice(js.indexOf('function ensureAtlas()'), js.indexOf('function renderStats()')), ctx);
    await ctx.ensureAtlas();
    assert.equal(atlas.byId.get('YD-01-005').name_zh, '干姜');
    assert.equal(atlas.byKbId.get('YD-01-005').name_zh, '土木香');
    assert.equal(atlas.byKbId.get('HB-01-0-050').name_zh, '干姜');
    assert.equal(atlas.byKbId.has('YD-01-006'), false);
  }
});

test('统一编号后主编号和炮制品编号都能回到同一条目', async () => {
  const js = readFileSync(require.resolve('../src/herbid/api/static/assets/app.js'), 'utf8');
  const item = {
    name_zh: '干姜', herb_id: 'HB-01-0-050',
    alias_ids: ['HB-01-0-050', 'HB-01-3-010'],
    linked_herbs: [
      { name_zh: '干姜', herb_id: 'HB-01-0-050' },
      { name_zh: '炮姜', herb_id: 'HB-01-3-010' },
    ],
  };
  const atlas = {};
  const ctx = {
    S: { atlas, cands: [] }, PART_TO_GROUP: {}, RISK: {},
    fetch: async () => ({ ok: true, json: () => ({ items: [item] }) }),
    $: () => ({}), esc: String, renderStats() {}, toast: assert.fail,
  };
  vm.runInNewContext(js.slice(js.indexOf('function ensureAtlas()'), js.indexOf('function renderStats()')), ctx);
  await ctx.ensureAtlas();
  assert.equal(atlas.byId.get(item.herb_id), item);
  for (const id of item.alias_ids) assert.equal(atlas.byKbId.get(id), item);
});
