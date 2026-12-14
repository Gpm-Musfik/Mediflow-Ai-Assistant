import unittest, io, json, os, tempfile
from wsgiref.util import setup_testing_defaults
from pathlib import Path
TMP=tempfile.TemporaryDirectory(); os.environ['DB_PATH']=str(Path(TMP.name)/'test.db')
from app import app, report

def call(path, data=None, cookie='',content='application/json'):
 env={}; setup_testing_defaults(env); env['PATH_INFO']=path; env['HTTP_COOKIE']=cookie
 if data is not None:
  b=json.dumps(data).encode(); env.update(REQUEST_METHOD='POST',CONTENT_LENGTH=str(len(b)),CONTENT_TYPE=content); env['wsgi.input']=io.BytesIO(b)
 result=[]
 body=b''.join(app(env,lambda status,headers:result.extend([status,dict(headers)])))
 return int(result[0].split()[0]),result[1],body
class Tests(unittest.TestCase):
 def test_workflow(self):
  status,h,b=call('/'); self.assertEqual(status,200); self.assertIn(b'Thesis V3',b); a=h['Set-Cookie'].split(';')[0]
  _,h,_=call('/'); z=h['Set-Cookie'].split(';')[0]; self.assertNotEqual(a,z)
  self.assertEqual(call('/health')[0],200); self.assertEqual(call('/api/research')[0],200)
  vals=[4,40,1,12,0,0,1]; self.assertEqual(call('/api/predict',{'features':vals},a)[0],200)
  rows=lambda c:json.loads(call('/api/cases',cookie=c)[2]); self.assertEqual(len(rows(a)),12); self.assertEqual(len(rows(z)),12)
  self.assertEqual(call('/api/save',{'features':vals,'appointment':'2027-01-01'},a)[0],200); self.assertEqual(len(rows(a)),13); self.assertEqual(len(rows(z)),12)
  ident=rows(a)[0]['id']; call('/api/delete',{'id':ident},z); self.assertEqual(len(rows(a)),13)
  call('/api/save',{'id':ident,'features':[5,40,1,12,0,0,1],'appointment':''},a); self.assertEqual(rows(a)[0]['features'][0],5)
  self.assertEqual(call('/api/export',cookie=a)[0],200); call('/api/delete',{'id':ident},a); self.assertEqual(len(rows(a)),12)
  self.assertEqual(call('/api/predict',{'features':[999]*7},a)[0],400); self.assertEqual(call('/api/save',{'features':vals},a,'text/plain')[0],403)
 def test_research(self):
  self.assertEqual(sum(v['rows'] for v in report['partitions'].values()),report['rows']); self.assertEqual(sum(v['patients'] for v in report['partitions'].values()),report['patients']); self.assertEqual(report['bootstrap_valid'],200); self.assertTrue(0<report['threshold']<1)
if __name__=='__main__': unittest.main()
