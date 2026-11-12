"""Round-16 core over a Unix socket; no Python inference or search budget.
Run the parent harness through bench/capped. Its child inherits the admission
scope, memory limit, DISPLAY removal and closed stdin. Explicit NextPeriod facts bind the predecessor in timed rules.
"""
from __future__ import annotations
import collections,json,os,pathlib,re,socket,subprocess,tempfile,time
from . import metta

NAME = 'Core (pln-core r16)'

def parse(s):
    tokens=iter(re.findall(r'\(|\)|[^\s()]+',s))
    def read(t):
        if t!='(':
            try:return float(t) if any(c in t for c in '.eE') else int(t)
            except ValueError:return t
        out=[]
        for t in tokens:
            if t==')':return out
            out.append(read(t))
        raise ValueError(s)
    return read(next(tokens))
def sexp(x):return '('+' '.join(map(sexp,x))+')' if isinstance(x,list) else str(x)
def replace(x,bindings):
    return [replace(y,bindings) for y in x] if isinstance(x,list) else bindings.get(x,x)
def binary(x):
    if not isinstance(x,list):return x
    y=list(map(binary,x))
    return [y[0],y[1],binary([y[0],*y[2:]])] if y[0] in ('And','Or') and len(y)>3 else y

def temporal(stmt):
    # Preserve the harness's explicit NextPeriod facts and time arguments.
    return ['=>',*stmt[1:]] if isinstance(stmt,list) and stmt[0]=='Implication' else stmt

class CoreSession:
    def __init__(self, timeout=120):
        self.timeout=timeout;self.commands=[];self.rounds=[];self.peak_mb=0;self.proc=None
        self.tmp=tempfile.TemporaryDirectory(prefix='pln-core-r16-')
        self.artifacts=pathlib.Path(os.environ.get('CORE_ARTIFACTS',self.tmp.name));self.artifacts.mkdir(parents=True,exist_ok=True)
        self.log=(self.artifacts/'input.metta').open('w')
        self.start()
    def start(self):
        path=str(pathlib.Path(self.tmp.name)/'core.sock')
        pathlib.Path(path).unlink(missing_ok=True)
        self.err=(self.artifacts/'core.stderr').open('a')
        self.proc=subprocess.Popen([os.environ.get('PLN_BINARY','/nexus/Dev/OpenCog/pln-core/target/release/pln'),'--socket',path],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=self.err,env={**{k:v for k,v in os.environ.items() if k!='DISPLAY'},'PLN_SHARED':'1'})
        deadline=time.monotonic()+30
        while not os.path.exists(path):
            if self.proc.poll() is not None:raise RuntimeError('core exited during startup')
            if time.monotonic()>deadline:raise TimeoutError('core startup')
            time.sleep(.005)
        self.sock=socket.socket(socket.AF_UNIX);self.sock.connect(path);self.io=self.sock.makefile('rwb')
        for code in self.commands:self.call(code,30)
    def call(self,code,timeout):
        self.sock.settimeout(max(.001,timeout));self.io.write((code+'\n').encode());self.io.flush()
        line=self.io.readline()
        if not line:raise RuntimeError('core exited')
        d=json.loads(line)
        if 'error' in d:raise RuntimeError(d['error'])
        if d['results']==['False']:raise ValueError('core rejected '+code)
        status=pathlib.Path(f'/proc/{self.proc.pid}/status').read_text()
        m=re.search(r'VmHWM:\s+(\d+)',status)
        if m:self.peak_mb=max(self.peak_mb,int(m[1])/1024)
        return d
    def tell(self,src,stmt,tv):
        code='!'+sexp(['tell',src,binary(stmt),tv])
        self.call(code,120);self.commands.append(code);self.log.write(code+'\n');self.log.flush()
    def ask_many(self,queries,round_name,started=None):
        start=time.perf_counter() if started is None else started;answers={};records=[];failure=None
        try:
            for key,stmt in queries:
                code='!'+sexp(['ask',binary(stmt)]);self.log.write(code+'\n');self.log.flush()
                d=self.call(code,self.timeout-(time.perf_counter()-start));q=d['queries'][0];records.append(q)
                assert not q['incomplete']
                answers[key]=q['tvs'][0][0]
                if time.perf_counter()-start>=self.timeout:raise TimeoutError('round deadline')
        except (TimeoutError,socket.timeout) as e:
            failure='120 s round limit';answers={};self.stop()
        elapsed=time.perf_counter()-start
        row=dict(round=round_name,seconds=elapsed,queries=records,failed=failure,peak_mb=self.peak_mb)
        self.rounds.append(row);(self.artifacts/f'round-{len(self.rounds):02}.json').write_text(json.dumps(row))
        if failure:self.start()
        return answers
    def stop(self):
        if self.proc is None:return
        try:self.io.close();self.sock.close()
        except OSError:pass
        if self.proc.poll() is None:self.proc.terminate()
        self.proc.wait(timeout=10);self.err.close();self.proc=None
    def close(self):
        self.stop();self.log.close();self.tmp.cleanup()

class CoreBackend:
    name=NAME
    def __init__(self,statements=metta,learned=False,node_predicates=True):
        self.node_predicates=node_predicates;self.statements=statements;self.learned=learned;self.core=CoreSession();self.times={};self.counts=collections.defaultdict(dict);self.rate_sources={}
    def encode(self,x):
        if not isinstance(x,list):return x
        if self.node_predicates and len(x)==3 and x[0] not in ('And','Or','=>','NextPeriod') and isinstance(x[1],str) and not x[1].startswith('$'):
            return [x[0]+'__'+x[1],self.encode(x[2])]
        return [self.encode(y) for y in x]
    def ingest(self,lines):
        for line in lines:
            _,src,stmt,tv=parse(line)
            stmt=temporal(stmt)
            self.core.tell(src,self.encode(stmt),tv)
            if stmt[0] not in ('=>','And','Or','Not','NextPeriod') and isinstance(stmt[-1],str) and not stmt[-1].startswith('$') and tv[0]=='STV':
                self.counts[sexp(stmt[:-1])][stmt[-1]]=tv[1]
    def rates(self):
        # Explicit empirical class rates, using only the labels/observations
        # supplied to every learner. Same data also remain as countable facts.
        for prefix,values in sorted(self.counts.items()):
            n=len(values);src='rate-'+str(len(self.core.commands));stmt=['=>','True',parse(prefix)+['$time']]
            old=self.rate_sources.get(prefix)
            # Install only the initial snapshot; never accumulate snapshots.
            if old:continue
            self.core.tell(src,self.encode(stmt),['STV',sum(values.values())/n,n/(n+800)])
            self.rate_sources[prefix]=src
    def begin(self,network,rates,history):
        rules=self.statements.rules(network,rates,learned=True) if self.learned else self.statements.rules(network,rates)
        self.ingest(rules)
        for period,observation in history:
            self.ingest(self.statements.observation_facts(observation));self.resolve(period,observation)
        self.rates()
    def beliefs(self,observation,keys,budget):
        start=time.perf_counter()
        self.ingest(self.statements.observation_facts(observation))
        return self.core.ask_many([(key,self.encode(list(key))) for key in keys],observation.period,started=start)
    def resolve(self,period,observation):self.ingest(self.statements.resolution_facts(period,observation))
    def summary(self):return dict(core_rounds=self.core.rounds,core_failures=sum(bool(r['failed']) for r in self.core.rounds),core_peak_mb=self.core.peak_mb,core_encoding=('per-node predicates' if self.node_predicates else 'original node arguments')+' and flat explicit time indices; class -> feature; initial empirical class rates'+('; native rule counting' if self.learned else ''),core_budget=None)
    def close(self):self.core.close()
