#!/usr/bin/env python3
"""Pre-calibration of one GPU, using stock vLLM only. Read PRECALIBRATION.md first.

    python precalibrate.py clock  --model /path/to/Llama-3.1-8B-Instruct
    python precalibrate.py memory --model ...
    python precalibrate.py spread --model ...

Run in this order. Results go to precalibration.json, raw samples and logs to precalibration_raw/.
The clock lock needs root or password-less sudo for nvidia-smi and is released at the end.
"""
import argparse
import atexit
import json
import math
import os
import queue
import re
import signal
import statistics as st
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
WORKLOAD = os.path.join(HERE, '..', 'workloads', 'llama-3.1-8b-instruct', 'workload.json')
SMI = ['nvidia-smi']
MARK = '@@PRECAL '
SAMPLE_MS = 100
MIN_SAMPLE_FRACTION = 0.8     # a window with fewer samples than this is not judged
EDGE_S = 0.5                  # cut from both ends of a timed window
STOCK_LINE_PCT = 0.5          # fixed line, see PRECALIBRATION.md
# Idle (0x1), application clocks (0x2) and sync boost (0x10) are not throttling.
THROTTLE = {0x4: 'sw_power_cap', 0x8: 'hw_slowdown', 0x20: 'sw_thermal', 0x40: 'hw_thermal', 0x80: 'hw_power_brake'}


def stop(msg):
    sys.exit('STOP: ' + msg)


# ---------------------------------------------------------------- GPU
class Gpu:
    def __init__(self, index):
        self.i, self.locked = str(index), False

    def smi(self, *a):
        r = subprocess.run(SMI + ['-i', self.i] + list(a), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode:
            stop('nvidia-smi %s: %s' % (' '.join(a), r.stdout.strip()))
        return r.stdout.strip()

    def query(self, fields):
        return [x.strip() for x in self.smi('--query-gpu=' + fields, '--format=csv,noheader,nounits').split(',')]

    def identity(self):
        n, u, d, p = self.query('name,uuid,driver_version,power.limit')
        return {'name': n, 'uuid': u, 'driver': d, 'power_limit_w': float(p)}

    def supported(self):
        t = self.smi('--query-supported-clocks=gr', '--format=csv,noheader,nounits')
        return sorted({int(x) for x in t.split() if x.isdigit()}, reverse=True)

    def busy(self):
        return self.smi('--query-compute-apps=pid', '--format=csv,noheader')

    def wait_idle(self, seconds=180):
        t0 = time.time()
        while self.busy():
            if time.time() - t0 > seconds:
                stop('another process uses the GPU: ' + self.busy().replace('\n', ' '))
            time.sleep(2)

    def _root(self, *a):
        pre = [] if getattr(os, 'geteuid', lambda: 0)() == 0 else ['sudo', '-n']
        r = subprocess.run(pre + SMI + ['-i', self.i] + list(a), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        return r.returncode, r.stdout.strip()

    def lock(self, mhz):
        rc, out = self._root('-lgc', '%d,%d' % (mhz, mhz))
        if rc:
            stop('cannot lock the clock (root or sudo -n is needed): ' + out)
        self.locked = True
        time.sleep(3)

    def unlock(self):
        if self.locked:
            rc, out = self._root('-rgc')
            self.locked = rc != 0
            if rc:
                print('WARNING: clock lock not released, run "sudo nvidia-smi -i %s -rgc": %s' % (self.i, out), file=sys.stderr)


class Sampler:
    """Clock, power, temperature and throttle reasons every 100 ms."""

    def __init__(self, gpu, path):
        self.path = path
        self.f = open(path, 'w')
        self.p = subprocess.Popen(SMI + ['-i', gpu.i, '--query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active',
                                         '--format=csv,noheader,nounits', '-lms', str(SAMPLE_MS)], stdout=self.f, stderr=subprocess.DEVNULL)

    def rows(self):
        out = []
        with open(self.path, errors='replace') as f:
            for ln in f:
                c = [x.strip() for x in ln.split(',')]
                try:
                    out.append((datetime.strptime(c[0], '%Y/%m/%d %H:%M:%S.%f'), int(c[1]), float(c[2]), int(c[3]), int(c[4], 16)))
                except (ValueError, IndexError):
                    pass
        return out

    def close(self):
        self.p.terminate()
        self.p.wait()
        self.f.close()


def judge(sampler, spans, lo=None, hi=None):
    """Samples inside the generate calls only. Judged by the lowest clock, never by the mean."""
    time.sleep(1.0)
    cut = timedelta(seconds=EDGE_S)
    rows = sampler.rows()
    s, want = [], 0.0
    for a, b in spans:
        s += [r for r in rows if a + cut <= r[0] <= b - cut]
        want += max(0.0, (b - a).total_seconds() - 2 * EDGE_S) * 1000 / SAMPLE_MS
    if not s or len(s) < MIN_SAMPLE_FRACTION * want:
        return {'valid': False, 'why': ['too few samples (%d of %d)' % (len(s), want)], 'samples': len(s)}
    hits = {}
    for r in s:
        for bit, name in THROTTLE.items():
            if r[4] & bit:
                hits[name] = hits.get(name, 0) + 1
    clk = [r[1] for r in s]
    why = ['throttle: %s in %d samples' % kv for kv in sorted(hits.items())]
    if lo is not None and min(clk) < lo:
        why.append('lowest clock %d MHz below %d' % (min(clk), math.ceil(lo)))
    if hi is not None and max(clk) > hi:
        why.append('highest clock %d MHz above %d' % (max(clk), hi))
    return {'valid': not why, 'why': why, 'samples': len(s), 'clock_min_mhz': min(clk), 'clock_max_mhz': max(clk),
            'power_max_w': max(r[2] for r in s), 'temp_max_c': max(r[3] for r in s), 'throttle_samples': hits}


# ---------------------------------------------------------------- stock vLLM in its own process
def worker(model, util, wl):
    """One vLLM process. Reads "gen" or "quit" lines, answers with marked lines."""
    import random
    from vllm import LLM, SamplingParams

    def say(**k):
        sys.stdout.write('\n' + MARK + json.dumps(k) + '\n')
        sys.stdout.flush()
    # Prefix caching is off: the same prompts are generated again and again, and on a GPU with
    # enough memory a cache hit would remove the prefill work that is being timed.
    llm = LLM(model=model, dtype=wl['dtype'], max_model_len=wl['max_model_len'], gpu_memory_utilization=util,
              seed=wl['engine_seed'], enable_prefix_caching=False)
    rnd = random.Random(wl['prompt_seed'])
    top = min(30000, llm.get_tokenizer().vocab_size)
    prompts = [{'prompt_token_ids': [rnd.randrange(100, top) for _ in range(wl['input_tokens'])]} for _ in range(wl['batch'])]
    sp = SamplingParams(max_tokens=wl['output_tokens'], min_tokens=wl['output_tokens'], ignore_eos=True, temperature=0.0)
    say(ready=True)
    for ln in sys.stdin:
        if ln.strip() != 'gen':
            break
        a, t = datetime.now(), time.perf_counter()
        out = llm.generate(prompts, sp, use_tqdm=False)
        dt, b = time.perf_counter() - t, datetime.now()
        if any(len(o.outputs[0].token_ids) != wl['output_tokens'] for o in out):
            say(error='output length differs from the workload')
            break
        say(seconds=dt, a=a.isoformat(timespec='microseconds'), b=b.isoformat(timespec='microseconds'))


class Stock:
    def __init__(self, args, gpu, log):
        gpu.wait_idle()
        env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=gpu.i, VLLM_ENABLE_V1_MULTIPROCESSING='0')
        env.pop('TMS_PIECE_CAPTURE', None)      # stock, without the start-up hook
        env.update(VLLM_USE_FLASHINFER_SAMPLER='0', HF_HUB_OFFLINE='1', VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1',
                   VLLM_DISABLE_COMPILE_CACHE='1', TORCHINDUCTOR_COMPILE_THREADS='1')
        self.log, self.q = log, queue.Queue()
        self.p = subprocess.Popen([sys.executable, '-u', os.path.abspath(__file__), '_worker', args.model, str(args.util), os.path.abspath(args.workload)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=env)
        threading.Thread(target=self._read, daemon=True).start()
        try:
            self._get(args.start_timeout)
        except BaseException:
            self.close()
            raise

    def _read(self):
        with open(self.log, 'w', encoding='utf-8', errors='replace') as f:
            for ln in self.p.stdout:
                f.write(ln)
                f.flush()
                if ln.startswith(MARK):
                    self.q.put(json.loads(ln[len(MARK):]))
        self.q.put(None)

    def _get(self, timeout):
        try:
            m = self.q.get(timeout=timeout)
        except queue.Empty:
            self.p.kill()
            stop('vLLM did not answer in %d s, see %s' % (timeout, self.log))
        if m is None or 'error' in m:
            stop('vLLM failed (%s), see %s' % ((m or {}).get('error', 'process ended'), self.log))
        return m

    def gen(self):
        try:
            self.p.stdin.write('gen\n')
            self.p.stdin.flush()
        except OSError:
            pass
        m = self._get(3600)
        return m['seconds'], (datetime.fromisoformat(m['a']), datetime.fromisoformat(m['b']))

    def kv_gib(self):
        with open(self.log, encoding='utf-8', errors='replace') as f:
            g = re.findall(r'Available KV cache memory: ([0-9.]+) GiB', f.read())
        if not g:
            stop('no KV cache size in the vLLM log ' + self.log)
        return float(g[-1])

    def close(self):
        if self.p.poll() is None:
            try:
                self.p.stdin.write('quit\n')
                self.p.stdin.close()
                self.p.wait(60)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            finally:
                if self.p.poll() is None:
                    self.p.kill()
                    self.p.wait()


# ---------------------------------------------------------------- numbers
def pct_range(x):
    return (max(x) - min(x)) / min(x) * 100


def cv_pct(x):
    return st.stdev(x) / st.mean(x) * 100


def halves_pct(x):
    h = len(x) // 2
    return (st.median(x[-h:]) / st.median(x[:h]) - 1) * 100


def measure(stock, n):
    x, spans = [], []
    for _ in range(n):
        s, w = stock.gen()
        x.append(s)
        spans.append(w)
    return x, spans


def settle(stock, gpu, n=3, limit_s=900):
    """Warm up until the temperature moves by at most 1 C over n calls."""
    t0, temps = time.time(), []
    while True:
        stock.gen()
        temps.append(int(gpu.query('temperature.gpu')[0]))
        if len(temps) >= n and max(temps[-n:]) - min(temps[-n:]) <= 1:
            return True
        if time.time() - t0 > limit_s:
            return False


def pick_plateau(points, slack=1.5):
    """Highest held clock on the plateau of the spread.
    Plateau level = median spread of the lower half of the held clocks. A clock is on the plateau
    while neither it nor any lower held clock exceeds slack x level."""
    held = sorted((p for p in points if p['held']), key=lambda p: p['mhz'])
    if len(held) < 4:
        return None, 'only %d clocks held, at least 4 are needed to see a plateau: add lower clocks with --clocks' % len(held)
    level = st.median(p['cv_pct'] for p in held[:(len(held) + 1) // 2])
    best = None
    for p in held:
        if p['cv_pct'] > slack * level:
            break
        best = p['mhz']
    if best is None:
        return None, 'the lowest clock is noisier than the plateau: add lower clocks or more --reps'
    return best, 'plateau level %.4f%%, limit %.4f%%' % (level, slack * level)


def grid(supported, points, floor):
    c = [x for x in supported if x >= floor * supported[0]]
    if len(c) <= points:
        return c
    return sorted({c[round(k * (len(c) - 1) / (points - 1))] for k in range(points)}, reverse=True)


# ---------------------------------------------------------------- state
def load(args, gpu, need):
    me = gpu.identity()
    d = {'gpu': me}
    if os.path.exists(args.out):
        with open(args.out) as f:
            d = json.load(f)
    if d['gpu'] != me:
        stop('%s was made for %s; this GPU is %s. Start over with another --out' % (args.out, d['gpu'], me))
    for k in need:
        if not d.get(k, {}).get('ready'):
            stop('run "%s" first (its result must be ready)' % k)
    return d


def save(args, d):
    with open(args.out + '.tmp', 'w') as f:
        json.dump(d, f, indent=1)
    os.replace(args.out + '.tmp', args.out)


# ---------------------------------------------------------------- 1 clock
def cmd_clock(args, gpu, wl):
    d = load(args, gpu, [])
    sup = gpu.supported()
    if not sup:
        stop('nvidia-smi lists no supported clocks')
    if args.clocks:
        clocks = sorted({int(x) for x in args.clocks.split(',')}, reverse=True)
        bad = [c for c in clocks if c not in sup]
        if bad:
            stop('not supported by this GPU: %s' % bad)
    else:
        clocks = grid(sup, args.points, args.floor)
    if args.fixed and len(clocks) != 1:
        stop('--fixed needs exactly one clock in --clocks')
    print('clocks to scan:', clocks, flush=True)
    for k in ('clock', 'memory', 'spread'):
        d.pop(k, None)                          # later steps depend on the clock
    d['clock'] = res = {'ready': False, 'allow_below_pct': args.allow_below, 'util': args.util, 'scan': [], 'confirm': []}
    save(args, d)
    sampler = Sampler(gpu, os.path.join(args.raw, 'clock.csv'))
    stock = None
    try:
        gpu.lock(clocks[0])
        stock = Stock(args, gpu, os.path.join(args.raw, 'clock.log'))
        for m in clocks:
            gpu.lock(m)
            steady = settle(stock, gpu)
            x, spans = measure(stock, args.reps)
            j = judge(sampler, spans, lo=m * (1 - args.allow_below / 100))
            p = {'mhz': m, 'held': j['valid'] and steady, 'steady_temperature': steady, 'seconds_median': st.median(x),
                 'cv_pct': cv_pct(x), 'range_pct': pct_range(x), 'half_to_half_pct': halves_pct(x), 'seconds': x}
            p.update(j)
            res['scan'].append(p)
            save(args, d)
            print('%5d MHz %-4s lowest %s  power %s W  %s C  cv %.4f%%  %.3f s  %s' % (
                m, 'held' if p['held'] else 'no', p.get('clock_min_mhz'), p.get('power_max_w'), p.get('temp_max_c'),
                p['cv_pct'], p['seconds_median'], '; '.join(p['why'])), flush=True)
        pool = list(res['scan'])
        while True:
            if args.fixed:
                pick, why = (clocks[0], '--fixed') if pool[0]['held'] else (None, 'the fixed clock does not hold')
            else:
                pick, why = pick_plateau(pool)
            res['rule'] = why
            if pick is None:
                print('no clock chosen:', why)
                break
            print('confirming %d MHz for %g minutes (%s)' % (pick, args.minutes, why), flush=True)
            gpu.lock(pick)
            steady = settle(stock, gpu)
            x, spans, t0 = [], [], time.time()
            while time.time() - t0 < args.minutes * 60 or len(x) < 4:
                a, b = measure(stock, 1)
                x += a
                spans += b
            c = judge(sampler, spans, lo=pick * (1 - args.allow_below / 100))
            c.update(mhz=pick, steady_temperature=steady, minutes=args.minutes, calls=len(x), cv_pct=cv_pct(x), range_pct=pct_range(x),
                     half_to_half_pct=halves_pct(x))
            c['ok'] = c['valid'] and steady and c['range_pct'] <= STOCK_LINE_PCT
            res['confirm'].append(c)
            if c['ok']:
                res.update(ready=True, mhz=pick, clock_min_mhz=c['clock_min_mhz'], clock_max_mhz=c['clock_max_mhz'],
                           tolerance_pct=round((pick - min(pick, c['clock_min_mhz'])) / pick * 100, 3))
                print('clock: %d MHz, accepted range %d-%d MHz' % (pick, c['clock_min_mhz'], c['clock_max_mhz']))
                break
            save(args, d)
            print('%d MHz not confirmed: range %.3f%% %s' % (pick, c['range_pct'], '; '.join(c['why'])), flush=True)
            if args.fixed:
                break
            pool = [p for p in pool if p['mhz'] < pick]
        save(args, d)
    finally:
        try:
            if stock:
                stock.close()
            sampler.close()
        finally:
            gpu.unlock()
    return res['ready']


# ---------------------------------------------------------------- 2 memory
def work_amount(kv_gib, wl):
    """Requests that fit, and passes of decode needed for the batch."""
    per = (wl['input_tokens'] + wl['output_tokens']) * wl['kv_bytes_per_token']
    c = math.floor(kv_gib * 2 ** 30 / per)
    if not c:
        return {'concurrency': 0, 'passes': None, 'margin_mib_before_one_more_pass': None}
    passes = math.ceil(wl['batch'] / c)
    need = math.ceil(wl['batch'] / passes)       # requests that must fit to keep this number of passes
    return {'concurrency': c, 'passes': passes, 'margin_mib_before_one_more_pass': round((kv_gib * 2 ** 30 - need * per) / 2 ** 20, 1)}


def cmd_memory(args, gpu, wl):
    d = load(args, gpu, ['clock'])
    for k in ('memory', 'spread'):
        d.pop(k, None)
    save(args, d)
    starts = []
    try:
        gpu.lock(d['clock']['mhz'])
        for n in range(args.starts):
            s = Stock(args, gpu, os.path.join(args.raw, 'memory_%d.log' % (n + 1)))
            try:
                kv = s.kv_gib()
            finally:
                s.close()
            starts.append(dict(kv_gib=kv, **work_amount(kv, wl)))
            print('start %d: KV %.2f GiB, %s requests fit, %s passes' % (n + 1, kv, starts[-1]['concurrency'], starts[-1]['passes']), flush=True)
    finally:
        gpu.unlock()
    same = all(s == starts[0] for s in starts)
    d['memory'] = dict(starts[0], ready=bool(same and starts[0]['passes']), util=args.util, starts=starts)
    save(args, d)
    if not d['memory']['ready']:
        print('memory not ready: ' + ('no request fits, raise --util' if same else 'the starts differ'))
    return d['memory']['ready']


# ---------------------------------------------------------------- 3 spread
def processes_for(sd_pct, diff_pct):
    """Processes per side so that the standard error of the ratio of two medians is at most a quarter of the difference."""
    return max(3, math.ceil((1.2533 * sd_pct * math.sqrt(2) * 4 / diff_pct) ** 2))


def cmd_spread(args, gpu, wl):
    d = load(args, gpu, ['clock', 'memory'])
    d.pop('spread', None)
    save(args, d)
    args.util = d['memory']['util']
    c, runs = d['clock'], []
    sampler = Sampler(gpu, os.path.join(args.raw, 'spread.csv'))
    try:
        gpu.lock(c['mhz'])
        for n in range(args.processes):
            s = Stock(args, gpu, os.path.join(args.raw, 'spread_%d.log' % (n + 1)))
            try:
                kv = s.kv_gib()
                s.gen()                          # warm-up
                x, spans = measure(s, args.reps)
            finally:
                s.close()
            j = judge(sampler, spans, c['clock_min_mhz'], c['clock_max_mhz'])
            if kv != d['memory']['kv_gib']:
                j['why'].append('KV %.2f GiB differs from %.2f' % (kv, d['memory']['kv_gib']))
            if pct_range(x) > STOCK_LINE_PCT:
                j['why'].append('stock varies by %.3f%% within the run (line %.1f%%)' % (pct_range(x), STOCK_LINE_PCT))
            j['valid'] = not j['why']
            runs.append(dict(j, seconds=x, median=st.median(x), range_pct=pct_range(x)))
            print('process %d: %.4f s  range %.3f%%  %s' % (n + 1, st.median(x), pct_range(x), '; '.join(j['why']) or 'valid'), flush=True)
    finally:
        try:
            sampler.close()
        finally:
            gpu.unlock()
    bad = sum(not q['valid'] for q in runs)
    d['spread'] = r = {'ready': False, 'runs': runs, 'timed_calls_per_process': args.reps, 'invalid_runs': bad}
    if bad:
        print('spread not ready: %d invalid processes. Return to the clock and memory steps; nothing is averaged over invalid runs.' % bad)
    else:
        med = [q['median'] for q in runs]
        sd = cv_pct(med)
        r.update(ready=True, median_s=st.median(med), range_pct=pct_range(med), sd_pct=sd, half_to_half_pct=halves_pct(med),
                 processes_per_side_for_difference_pct={str(k): processes_for(sd, k) for k in (0.1, 0.25, 0.5, 1.0)},
                 smallest_difference_pct_with_these_runs=round(1.2533 * sd * math.sqrt(2) * 4 / math.sqrt(len(med)), 4))
        print('stock %.4f s, range %.3f%%, first to second half %+.3f%%' % (r['median_s'], r['range_pct'], r['half_to_half_pct']))
        print('processes per side for a difference of (%):', r['processes_per_side_for_difference_pct'])
    save(args, d)
    return r['ready']


# ---------------------------------------------------------------- entry
def check_model(path, wl):
    f = os.path.join(path, 'config.json')
    if not os.path.exists(f):
        stop('--model must be a local model folder with config.json')
    with open(f) as h:
        c = json.load(h)
    head = c.get('head_dim') or c['hidden_size'] // c['num_attention_heads']
    kv = 2 * c['num_hidden_layers'] * c['num_key_value_heads'] * head * 2
    if kv != wl['kv_bytes_per_token']:
        stop('the model needs %d KV bytes per token, the workload says %d: wrong model' % (kv, wl['kv_bytes_per_token']))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    def add(name, text):
        p = sub.add_parser(name, help=text)
        p.add_argument('--model', required=True, help='local model folder')
        p.add_argument('--gpu', type=int, default=0, help='nvidia-smi index')
        p.add_argument('--workload', default=WORKLOAD)
        p.add_argument('--out', default='precalibration.json')
        p.add_argument('--raw', default='precalibration_raw')
        p.add_argument('--start-timeout', type=int, default=1800, help='seconds for vLLM to start')
        return p
    p = add('clock', 'choose the fixed SM clock')
    p.add_argument('--util', type=float, default=0.9, help='gpu_memory_utilization')
    p.add_argument('--clocks', help='comma-separated clocks to scan (default: a grid of supported clocks)')
    p.add_argument('--points', type=int, default=10, help='grid size')
    p.add_argument('--floor', type=float, default=0.35, help='lowest clock of the grid as a fraction of the highest')
    p.add_argument('--reps', type=int, default=10, help='timed calls per clock')
    p.add_argument('--minutes', type=float, default=60, help='length of the confirmation')
    p.add_argument('--fixed', action='store_true', help='confirm the single clock in --clocks (another board of the same set)')
    p.add_argument('--allow-below', type=float, default=0.0, metavar='PCT', help='for GPUs that settle below the requested clock without throttling')
    p = add('memory', 'KV cache size, concurrency, passes')
    p.add_argument('--util', type=float, default=0.9, help='gpu_memory_utilization')
    p.add_argument('--starts', type=int, default=3)
    p = add('spread', 'spread of stock and number of repetitions')
    p.add_argument('--processes', type=int, default=10)
    p.add_argument('--reps', type=int, default=3, help='timed calls per process')
    args = ap.parse_args(argv)
    for k, least in (('reps', 4 if args.cmd == 'clock' else 2), ('processes', 4), ('starts', 2), ('points', 4)):
        if getattr(args, k, least) < least:
            stop('--%s must be at least %d' % (k, least))
    with open(args.workload) as f:
        wl = json.load(f)
    check_model(args.model, wl)
    os.makedirs(args.raw, exist_ok=True)
    gpu = Gpu(args.gpu)
    atexit.register(gpu.unlock)
    for name in ('SIGTERM', 'SIGHUP'):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: sys.exit('terminated'))
    if gpu.busy():
        stop('another process uses the GPU')
    ok = {'clock': cmd_clock, 'memory': cmd_memory, 'spread': cmd_spread}[args.cmd](args, gpu, wl)
    print('%s: %s (%s)' % (args.cmd, 'ready' if ok else 'NOT ready', args.out))
    return 0 if ok else 1


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '_worker':
        with open(sys.argv[4]) as _f:
            worker(sys.argv[2], float(sys.argv[3]), json.load(_f))
    else:
        sys.exit(main())
