"""Run from project root. Reads the frozen validation choices in rates.json."""
from pathlib import Path
import os,json,runpy,sys,time,hashlib,fcntl,subprocess
root=Path.cwd()
out=Path(__file__).resolve().parent
db=out/'runs'
db.mkdir(exist_ok=True)
rates=json.loads((out/'rates.json').read_text())
seed=22100
U='1-1-1-1-1-1-1-1'
def key(s):return (s not in [U,'8','4-4','5-2-1','1-2-5','1-7'],s.count('-')>3,s)
jobs=[(t,s) for s in sorted(rates['burgers_pde'],key=key) for t in rates]
def save(p,d):
 tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(d,indent=2,allow_nan=False));tmp.replace(p)
if len(sys.argv)==1:
 os.environ.update(XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 project=root/'data/19_global_lr_history'
 if project.exists():
  hist=json.loads((project/'index.json').read_text())
  assert hist['status']=='complete' and hist['verified_seed_runs']==16640
  for t,s in jobs:
   record=hist['tasks'][t][s]
   assert record['best_lr']==rates[t][s]==float(min(record['validation_final_mean'],key=record['validation_final_mean'].get))
 assert len(jobs)==256
 print('validated',len(jobs),time.ctime(),flush=True)
 for attempt in range(3):
  if all((db/f'{t}_{s}.json').exists() for t,s in jobs):break
  ps=[]
  for i in range(int(os.getenv('WORKERS','10'))):
   f=open(out/f'worker{i}.log','a')
   ps.append(subprocess.Popen([sys.executable,'-u',__file__,str(i)],stdout=f,stderr=f))
   time.sleep(.45)
  print([p.wait() for p in ps],flush=True)
  if not list(db.glob('*.json')):break
 assert all((db/f'{t}_{s}.json').exists() for t,s in jobs)
 print('complete',time.ctime())
 sys.exit()
import numpy as np,jax,optax
m=runpy.run_path('scripts/13_predictive_mechanism_tests.py')
jax.config.update('jax_enable_x64',False)
assert jax.default_backend()=='gpu'
data={k:m['make_'+k]() for k in rates}
project=root/'data/19_global_lr_history'
for t,d in data.items():
 if project.exists():
  with np.load(project/t/'dataset.npz') as z:
   for v in ['x','y']:
    for part,idx in [('train','train'),('validation','validation')]:
     np.testing.assert_array_equal(z[v+'_'+part],d[v+'_train'][z[idx+'_indices']])
    np.testing.assert_array_equal(z[v+'_test'],d[v+'_test'])
if sys.argv[1]=='0':
 save(out/'manifest.json',dict(seed_base=seed,epochs=500,n_seeds=10,batch_size=64,init_scale=.25,jax=jax.__version__,optax=optax.__version__,gpu=str(jax.devices()[0].device_kind),hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['scripts/13_predictive_mechanism_tests.py','src/dru_pqc/circuit.py','src/dru_pqc/tasks.py']},keys=np.asarray(jax.random.split(jax.random.PRNGKey(seed),10)).tolist()))
for t,s in jobs:
 p=db/f'{t}_{s}.json'
 if p.exists():continue
 with open(p.with_suffix('.lock'),'a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:continue
  if p.exists():continue
  lr=rates[t][s];d=data[t];start=time.time()
  print('start',t,s,lr,time.ctime())
  model=m['StandardDRUPQC'](n_qubits=6,schedule=[(int(x),int(x)) for x in s.split('-')],entangler='brickwall_cz')
  a=m['train_reg_lrs_vmap_f32'](model,d['x_train'],d['y_train'],d['x_test'],d['y_test'],[lr],epochs=500,n_seeds=10,seed_base=seed)[0]
  assert a.shape==(10,) and np.isfinite(a).all()
  save(p,dict(task=t,schedule=s,lr=lr,seed_base=seed,epochs=500,train_n=len(d['y_train']),test_n=len(d['y_test']),**m['summarize'](a)))
  print('done',s,a.mean(),round(time.time()-start,1),time.ctime())
  jax.clear_caches()
