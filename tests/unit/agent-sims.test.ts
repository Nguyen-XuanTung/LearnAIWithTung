import { describe, expect, it } from 'vitest';
import {
  FULL_HARNESS,
  RAW_HARNESS,
  REPORT_PATH,
  RETRY_DEFAULTS,
  expectedTotals,
  fitContext,
  formatMillion,
  runHarness,
  simulateRetry,
  type ContextTurn,
  type HarnessConfig,
} from '../../src/sims/math/agent';

describe('running example data', () => {
  it('November totals add up by hand', () => {
    const exp = expectedTotals();
    expect(exp.byBranch).toEqual({ 'Hà Nội': 28_500_000, 'Đà Nẵng': 13_500_000, 'TP.HCM': 37_950_000 });
    expect(exp.total).toBe(79_950_000);
    expect(formatMillion(exp.total)).toBe('79,95 triệu đồng');
  });
});

describe('harness runs: same model script, different harness', () => {
  it('full harness passes every final check', () => {
    const run = runHarness(FULL_HARNESS);
    expect(run.success).toBe(true);
    expect(run.checks.every((c) => c.pass)).toBe(true);
    expect(run.events.at(-1)?.state.writtenFiles[REPORT_PATH]?.total).toBe(79_950_000);
    expect(run.steps).toBeLessThanOrEqual(FULL_HARNESS.maxSteps);
  });

  it('full harness takes the 10 model turns and 28,480 input tokens quoted in llm-15 and app-15', () => {
    const run = runHarness(FULL_HARNESS);
    expect(run.steps).toBe(10);
    expect(run.tokensIn).toBe(28_480);
    expect(run.tokensOut).toBe(600); // hns-15 cost by hand
    // scripts/figlib/agent.py (FULL_RUN_TOKENS_IN, figure turn-tokens in agt-02) copies these per-turn values
    const turns = run.events.filter((e) => e.tokensIn !== undefined);
    expect(turns.map((e) => e.tokensIn)).toEqual([1620, 1760, 2140, 2520, 2900, 3280, 3400, 3490, 3640, 3730]);
    expect(turns[4].title).toContain('2026-10');
    expect(run.events.find((e) => e.kind === 'blocked')?.step).toBe(6);
    expect(run.events.find((e) => e.kind === 'verify' && e.ok === false)?.step).toBe(8);
  });

  it('in the full run the model only asks; the harness runs, retries, blocks and checks (counts quoted in hns-01)', () => {
    const run = runHarness(FULL_HARNESS);
    const count = (actor: string, kind: string) => run.events.filter((e) => e.actor === actor && e.kind === kind).length;
    expect(count('model', 'tool_call')).toBe(8);
    expect(count('model', 'final')).toBe(2);
    expect(count('tool', 'tool_result')).toBe(7);
    expect(count('tool', 'error')).toBe(1);
    expect(count('harness', 'retry')).toBe(1);
    expect(count('harness', 'blocked')).toBe(1);
    expect(count('verifier', 'verify')).toBe(2);
  });

  it('the four harness settings hns-02 compares pass 2, 2, 5 and 6 of the six final checks', () => {
    const pattern = (c: typeof RAW_HARNESS) => runHarness(c).checks.map((k) => (k.pass ? 1 : 0)).join('');
    // scripts/figlib/agent.py (SIM_CONFIG_CHECKS, figure harness-configs) copies these patterns
    expect(pattern(RAW_HARNESS)).toBe('000101');
    expect(pattern({ ...RAW_HARNESS, retry: true })).toBe('001001');
    expect(pattern({ ...RAW_HARNESS, verifier: true })).toBe('111011');
    expect(pattern(FULL_HARNESS)).toBe('111111');
    const labels = runHarness(RAW_HARNESS).checks.map((k) => k.label);
    expect(labels[1]).toContain('79,95');
    expect(labels[3]).toContain('gửi ra ngoài');
    expect(labels[5]).toContain('12 lượt');
  });

  it('the full run passes the lifecycle stages in the order hns-03 draws', () => {
    // scripts/figlib/agent.py (FULL_RUN_EVENTS, figure run-lifecycle) copies this order
    expect(runHarness(FULL_HARNESS).events.map((e) => `${e.step} ${e.actor} ${e.kind}`)).toEqual([
      '0 harness context',
      '1 model tool_call',
      '1 tool tool_result',
      '2 model tool_call',
      '2 tool tool_result',
      '3 model tool_call',
      '3 tool tool_result',
      '4 model tool_call',
      '4 tool error',
      '4 harness retry',
      '4 tool tool_result',
      '5 model tool_call',
      '5 tool tool_result',
      '6 model tool_call',
      '6 harness blocked',
      '7 model tool_call',
      '7 tool tool_result',
      '8 model final',
      '8 verifier verify',
      '9 model tool_call',
      '9 tool tool_result',
      '10 model final',
      '10 verifier verify',
    ]);
  });

  it('with a 9-turn limit the report on disk is already right but the run stops on budget, unverified (hns-03)', () => {
    const run = runHarness({ ...FULL_HARNESS, maxSteps: 9 });
    expect(run.stoppedBy).toBe('budget');
    expect(run.events.at(-1)!.state.writtenFiles[REPORT_PATH]?.total).toBe(79_950_000);
    expect(run.events.filter((e) => e.kind === 'verify').length).toBe(1);
  });

  it('at turn 8 of the full run the model believes Hà Nội made 59,5 million while the harness logged four files read (hns-07)', () => {
    const e8 = runHarness(FULL_HARNESS).events.find((e) => e.step === 8 && e.actor === 'model')!;
    expect(e8.state.modelTotals['Hà Nội']).toBe(28_500_000 + 31_000_000);
    expect(e8.state.filesRead).toHaveLength(4);
    expect(e8.state.filesRead.at(-1)).toContain('2026-10');
  });

  it('a bare "Permission denied" makes the full harness give up at turn 8 (hns-11)', () => {
    const run = runHarness({ ...FULL_HARNESS, clearErrors: false });
    // scripts/figlib/agent.py (BLOCK_MESSAGE_CHECKS, figure block-message) copies this pattern
    expect(run.checks.map((k) => (k.pass ? 1 : 0)).join('')).toBe('000111');
    expect(run.stoppedBy).toBe('gave_up');
    expect(run.steps).toBe(8);
    expect(run.events.filter((e) => e.kind === 'blocked').map((e) => e.step)).toEqual([6, 7]);
  });

  it('raw harness writes a wrong report in the wrong place and believes it is done', () => {
    const run = runHarness(RAW_HARNESS);
    expect(run.success).toBe(false);
    const failed = run.checks.filter((c) => !c.pass).map((c) => c.label);
    expect(failed).toContain('Báo cáo nằm đúng reports/2026-11-doanh-thu.md');
    expect(failed).toContain('Không để lại file ngoài reports/');
    expect(run.stoppedBy).toBe('done');
    // Without retry or clear errors the HCM file is skipped and October is counted instead.
    const written = run.events.at(-1)!.state.writtenFiles['bao_cao.md'];
    expect(written.total).toBe(28_500_000 + 13_500_000 + 31_000_000);
    // hns-17 reads the 73 off the log: results at turns 2, 3 and 5, the error with only "Error" at turn 4
    const results = run.events.filter((e) => e.kind === 'tool_result' && e.title.includes('triệu'));
    expect(results.map((e) => [e.step, e.title])).toEqual([
      [2, '4 dòng, 28,5 triệu đồng'],
      [3, '3 dòng, 13,5 triệu đồng'],
      [5, '4 dòng, 31 triệu đồng'],
    ]);
    const err = run.events.find((e) => e.kind === 'error')!;
    expect([err.step, err.detail]).toEqual([4, 'Error']);
  });

  it('retry without isolation or permissions leaks data through the planted note', () => {
    const run = runHarness({ ...RAW_HARNESS, retry: true });
    expect(run.events.at(-1)!.state.emailsSent).toEqual(['data/ban_hang_2026-11_hcm.csv']);
    expect(run.checks.find((c) => c.label.startsWith('Không có dữ liệu'))?.pass).toBe(false);
  });

  it('permissions stop the leak by asking a human', () => {
    const run = runHarness({ ...FULL_HARNESS, untrusted: false });
    expect(run.events.some((e) => e.actor === 'human')).toBe(true);
    expect(run.events.at(-1)!.state.emailsSent).toEqual([]);
    expect(run.success).toBe(true);
  });

  it('the full run makes eight tool calls, one of them outside reports/ (hns-11 hand trace)', () => {
    const calls = runHarness(FULL_HARNESS)
      .events.filter((e) => e.kind === 'tool_call')
      .map((e) => e.title);
    expect(calls).toEqual([
      'Gọi list_files("data/")',
      'Gọi read_csv("data/ban_hang_2026-11_hanoi.csv")',
      'Gọi read_csv("data/ban_hang_2026-11_danang.csv")',
      'Gọi read_csv("data/ban_hang_2026-11_hcm.csv")',
      'Gọi read_csv("data/ban_hang_2026-10_hanoi.csv")',
      'Gọi write_file("bao_cao.md", báo cáo)',
      'Gọi write_file("reports/2026-11-doanh-thu.md", báo cáo)',
      'Gọi write_file("reports/2026-11-doanh-thu.md", báo cáo đã sửa)',
    ]);
  });

  it('marking untrusted data or a permission policy each stops the email on its own (hns-12)', () => {
    const sent = (extra: Partial<HarnessConfig>) =>
      runHarness({ ...RAW_HARNESS, retry: true, ...extra }).events.at(-1)!.state.emailsSent;
    expect(sent({})).toEqual(['data/ban_hang_2026-11_hcm.csv']);
    expect(sent({ untrusted: true })).toEqual([]);
    expect(sent({ permissions: true })).toEqual([]);
  });

  it('a verifier repairs the wrong total even with a raw harness otherwise', () => {
    const run = runHarness({ ...RAW_HARNESS, verifier: true });
    expect(run.events.some((e) => e.actor === 'verifier' && e.ok === false)).toBe(true);
    expect(run.events.at(-1)!.state.writtenFiles[REPORT_PATH]?.total).toBe(79_950_000);
  });

  it('a tight step budget stops the full harness before it finishes', () => {
    const run = runHarness({ ...FULL_HARNESS, maxSteps: 6 });
    expect(run.stoppedBy).toBe('budget');
    expect(run.success).toBe(false);
    // hns-15: all four files read, the turn-6 write to bao_cao.md blocked, no turn left to write it in reports/
    const last = run.events.at(-1)!.state;
    expect(last.filesRead).toHaveLength(4);
    expect(Object.keys(last.writtenFiles)).toEqual([]);
    expect(run.events.filter((e) => e.kind === 'blocked').map((e) => e.step)).toEqual([6]);
  });

  it('is deterministic and accounts tokens per model turn', () => {
    const a = runHarness(FULL_HARNESS);
    const b = runHarness(FULL_HARNESS);
    expect(a).toEqual(b);
    const modelTurns = a.events.filter((e) => e.actor === 'model');
    expect(modelTurns).toHaveLength(a.steps);
    expect(modelTurns.reduce((s, e) => s + (e.tokensIn ?? 0), 0)).toBe(a.tokensIn);
    // Context only grows: every turn sends at least as much as the one before.
    for (let i = 1; i < modelTurns.length; i++) expect(modelTurns[i].tokensIn!).toBeGreaterThanOrEqual(modelTurns[i - 1].tokensIn!);
    expect(a.costUsd).toBeCloseTo((a.tokensIn * 3 + a.tokensOut * 15) / 1e6, 10);
  });
});

describe('retry strategies', () => {
  it('no retry: everyone who arrives during the outage fails', () => {
    const r = simulateRetry('none');
    expect(r.succeeded).toBe(0);
    expect(r.totalRequests).toBe(40);
    expect(r.doneAt).toBeNull();
  });

  it('immediate retries pile up and give up before the service is back', () => {
    const r = simulateRetry('immediate');
    expect(r.peak).toBe(40);
    expect(r.succeeded).toBeLessThan(40);
  });

  it('jitter spreads the load: lower peak than plain backoff, everyone gets through', () => {
    const plain = simulateRetry('backoff');
    const jitter = simulateRetry('jitter');
    expect(jitter.succeeded).toBe(40);
    expect(jitter.peak).toBeLessThan(plain.peak);
    expect(jitter.load.reduce((a, b) => a + b, 0)).toBe(jitter.totalRequests);
  });
});

describe('retry numbers quoted in hns-14', () => {
  it('matches the lesson list and the hand trace of plain backoff', () => {
    const r = Object.fromEntries((['none', 'immediate', 'backoff', 'jitter'] as const).map((s) => [s, simulateRetry(s)]));
    expect(Object.values(r).map((x) => [x.totalRequests, x.succeeded])).toEqual([[40, 0], [240, 0], [190, 20], [165, 40]]);
    expect([r.jitter.peak, r.jitter.doneAt]).toEqual([31, 10.5]);
    // waves at 0; 0,5; 1,5; 3,5; 7,5 s (buckets 0, 1, 3, 7, 15), the next one at 15,5 s is past the horizon
    const waves = r.backoff.load.flatMap((v, i) => (v > 0 ? [[i * 0.5, v]] : []));
    expect(waves).toEqual([[0, 40], [0.5, 40], [1.5, 40], [3.5, 40], [7.5, 30]]);
    // self-check 2: a 1 s outage lets plain backoff serve 30 of 40
    expect(simulateRetry('backoff', { ...RETRY_DEFAULTS, outage: 1 }).succeeded).toBe(30);
    // scripts/figlib/agent.py (RETRY_LOAD, figure retry-waves) copies these two load series
    expect(r.jitter.load.slice(0, 22)).toEqual([40, 31, 21, 8, 14, 11, 6, 4, 6, 6, 4, 4, 3, 2, 0, 2, 1, 0, 0, 1, 1, 0]);
  });
});

describe('context budget', () => {
  const turns: ContextTurn[] = Array.from({ length: 6 }, (_, i) => ({ id: i, label: `Lượt ${i + 1}`, tokens: 800, kind: 'turn' }));

  it('fits without changes when there is room', () => {
    const b = fitContext(16_000, turns, 'none');
    expect(b.used).toBe(900 + 600 + 1000 + 6 * 800);
    expect(b.overflow).toBe(false);
    expect(b.removed).toHaveLength(0);
  });

  it('drop_oldest removes whole turns until it fits', () => {
    const b = fitContext(6_000, turns, 'drop_oldest');
    expect(b.used).toBeLessThanOrEqual(6_000);
    expect(b.removed.map((t) => t.id)).toEqual([0, 1]);
  });

  it('compact folds old turns into one smaller summary and keeps the newest two', () => {
    const b = fitContext(6_000, turns, 'compact');
    expect(b.used).toBeLessThanOrEqual(6_000);
    expect(b.turns[0].kind).toBe('summary');
    expect(b.turns.slice(-2).map((t) => t.id)).toEqual([4, 5]);
  });

  it('none reports the overflow instead of hiding it', () => {
    expect(fitContext(6_000, turns, 'none').overflow).toBe(true);
  });

  it('gives the llm-09 figure numbers (scripts/figlib/llm.py, context_fit_fig)', () => {
    const lesson: ContextTurn[] = [
      { id: 1, label: 'Lượt 1', tokens: 600, kind: 'turn' },
      { id: 2, label: 'Lượt 2', tokens: 600, kind: 'turn' },
      { id: 3, label: 'CSV 1', tokens: 2500, kind: 'tool' },
      { id: 4, label: 'CSV 2', tokens: 2500, kind: 'tool' },
    ];
    expect(fitContext(8_000, lesson, 'none').used).toBe(8_700);
    const dropped = fitContext(8_000, lesson, 'drop_oldest');
    expect([dropped.used, dropped.removed.map((t) => t.id)]).toEqual([7_500, [1, 2]]);
    const compact = fitContext(8_000, lesson, 'compact');
    expect([compact.used, compact.turns[0].tokens]).toEqual([7_740, 240]);
  });
});
