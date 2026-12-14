from pathlib import Path
import json, os, sqlite3, csv, io, secrets, re
from http.cookies import SimpleCookie
from contextlib import closing
from wsgiref.simple_server import make_server
import joblib, pandas as pd
from research import FEATURES, LABELS, train, synthetic, CalibratedModel
BASE=Path(__file__).resolve().parent
if not (BASE/'model.joblib').exists() or not (BASE/'metrics.json').exists(): train(synthetic(),'Synthetic demonstration (not clinical evidence)')
model=CalibratedModel(**joblib.load(BASE/'model.joblib')); report=json.loads((BASE/'metrics.json').read_text())
DB=os.getenv('DB_PATH',str(BASE/'demo-v3.db'))
def db():
 c=sqlite3.connect(DB); c.row_factory=sqlite3.Row; return c
with closing(db()) as c, c:
 c.execute('CREATE TABLE IF NOT EXISTS cases(id INTEGER PRIMARY KEY, owner TEXT NOT NULL, label TEXT NOT NULL, features TEXT NOT NULL, appointment TEXT NOT NULL)')
 c.execute('CREATE TABLE IF NOT EXISTS sessions(owner TEXT PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP)')
def session(owner):
 with closing(db()) as c,c:
  c.execute("DELETE FROM cases WHERE owner IN (SELECT owner FROM sessions WHERE created < datetime('now','-1 day'))")
  c.execute("DELETE FROM sessions WHERE created < datetime('now','-1 day')")
  if not c.execute('SELECT 1 FROM sessions WHERE owner=?',(owner,)).fetchone():
   c.execute('INSERT INTO sessions(owner) VALUES(?)',(owner,))
   for i,row in enumerate(synthetic()[FEATURES].head(12).values.tolist()): c.execute('INSERT INTO cases(owner,label,features,appointment) VALUES(?,?,?,?)',(owner,f'Demo case {i+1}',json.dumps(row),''))
def prediction(vals):
 p=float(model.predict_proba(pd.DataFrame([vals],columns=FEATURES))[0,1]); changes=[]
 for i,m in enumerate(report['medians']):
  alt=vals.copy(); alt[i]=m; q=float(model.predict_proba(pd.DataFrame([alt],columns=FEATURES))[0,1]); changes.append({'feature':LABELS[i],'delta':round((p-q)*100,2)})
 return {'score':round(p*100,1),'explanations':sorted(changes,key=lambda x:abs(x['delta']),reverse=True)}
def app(env,start):
 cookie=SimpleCookie()
 try: cookie.load(env.get('HTTP_COOKIE',''))
 except Exception: pass
 owner=cookie['mf_session'].value if 'mf_session' in cookie else ''
 if not re.fullmatch(r'[a-f0-9]{64}',owner): owner=secrets.token_hex(32)
 secure='; Secure' if os.getenv('RENDER') or env.get('wsgi.url_scheme')=='https' else ''
 def send(data,status='200 OK',kind='application/json',extra=[]):
  b=data if isinstance(data,bytes) else json.dumps(data).encode(); start(status,[('Content-Type',kind),('Content-Length',str(len(b))),('Cache-Control','no-store'),('X-Content-Type-Options','nosniff'),('X-Frame-Options','DENY'),('Referrer-Policy','no-referrer'),('Set-Cookie',f'mf_session={owner}; Path=/; HttpOnly; SameSite=Strict; Max-Age=86400{secure}')]+extra); return [b]
 path=env['PATH_INFO']; method=env['REQUEST_METHOD']
 try:
  if path=='/' and method in ('GET','HEAD'): return send((BASE/'index.html').read_bytes(),'200 OK','text/html; charset=utf-8')
  if path=='/health':
   with closing(db()) as c: c.execute('SELECT 1 FROM cases LIMIT 1')
   return send({'status':'ok','version':'3.0','template_exists':(BASE/'index.html').is_file(),'source':report['source']})
  if path=='/api/research' and method=='GET': return send(report)
  if path in ('/api/cases','/api/export','/api/save','/api/delete'): session(owner)
  if path=='/api/cases' and method=='GET':
   with closing(db()) as c: rows=[dict(r) for r in c.execute('SELECT * FROM cases WHERE owner=? ORDER BY id DESC',(owner,))]
   for r in rows: r['features']=json.loads(r['features']); r.update(prediction(r['features']))
   return send(rows)
  if path=='/api/export':
   out=io.StringIO(); w=csv.writer(out); w.writerow(['id','demo_label',*FEATURES,'appointment']);
   with closing(db()) as c:
    for r in c.execute('SELECT * FROM cases WHERE owner=?',(owner,)): w.writerow([r['id'],r['label'],*json.loads(r['features']),r['appointment']])
   return send(out.getvalue().encode(),kind='text/csv',extra=[('Content-Disposition','attachment; filename=demo-cases.csv')])
  if method=='POST' and path in ('/api/save','/api/delete','/api/predict'):
   if env.get('CONTENT_TYPE','').split(';')[0]!='application/json' or env.get('HTTP_SEC_FETCH_SITE')=='cross-site': return send({'error':'JSON same-site requests only'},'403 Forbidden')
   n=int(env.get('CONTENT_LENGTH') or 0)
   if n<1 or n>10000: return send({'error':'Request too large'},'413 Payload Too Large')
   d=json.loads(env['wsgi.input'].read(n)); ident=int(d.get('id') or 0)
   if path=='/api/delete':
    with closing(db()) as c,c: c.execute('DELETE FROM cases WHERE id=? AND owner=?',(ident,owner))
    return send({'ok':True})
   vals=d['features']; limits=[(1,14),(0,150),(0,6),(0,100),(0,100),(0,100),(0,100)]
   if len(vals)!=7 or any(type(v)!=int or not lo<=v<=hi for v,(lo,hi) in zip(vals,limits)): raise ValueError('Invalid feature values')
   if path=='/api/predict': return send(prediction(vals))
   from datetime import date
   appointment=d.get('appointment',''); appointment=date.fromisoformat(appointment).isoformat() if appointment else ''
   with closing(db()) as c,c:
    if ident: c.execute('UPDATE cases SET features=?,appointment=? WHERE id=? AND owner=?',(json.dumps(vals),appointment,ident,owner))
    else:
     if c.execute('SELECT COUNT(*) FROM cases WHERE owner=?',(owner,)).fetchone()[0]>=100: return send({'error':'Demo limit reached'},'400 Bad Request')
     cur=c.execute('INSERT INTO cases(owner,label,features,appointment) VALUES(?,?,?,?)',(owner,'Demo case',json.dumps(vals),appointment)); c.execute('UPDATE cases SET label=? WHERE id=?',(f'Demo case {cur.lastrowid}',cur.lastrowid))
   return send({'ok':True})
  return send({'error':'Not found'},'404 Not Found')
 except (ValueError,KeyError,TypeError): return send({'error':'Invalid input'},'400 Bad Request')
 except Exception:
  import traceback; traceback.print_exc(); return send({'error':'Server error'},'500 Internal Server Error')
if __name__=='__main__':
 with make_server('0.0.0.0',int(os.getenv('PORT','5000')),app) as server: server.serve_forever()
