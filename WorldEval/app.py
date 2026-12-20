"""WorldEval-TTDS local dashboard. Run: python app.py --port 8000."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse
import json
import threading
from src.constants import MAX_BYTES
from src.data_processing import parse_csv
from src.synthetic_data import generate_benchmark,generate_policy_tasks,episodes_csv
from src.evaluator import fit_evaluator,evaluate_episodes,evaluate_csv

ROOT=Path(__file__).resolve().parent

class AppState:
    def __init__(self):
        self.lock=threading.Lock()
        files=[ROOT/'datasets'/f'{s}.csv' for s in ['train','calibration','validation','test']]
        if all(p.exists() for p in files):
            self.benchmark=[e for p in files for e in parse_csv(p.read_text(encoding='utf-8'))]
        else:
            self.benchmark=generate_benchmark()
        self.test=[e for e in self.benchmark if e.split=='test']
        self.evaluator=fit_evaluator(self.benchmark,'logistic_regression')
        demo_file=ROOT/'datasets'/'sample_evaluation.csv'
        self.sample=demo_file.read_text(encoding='utf-8') if demo_file.exists() else episodes_csv(generate_policy_tasks()[0],evaluation=True)

    def status(self):
        evaluator=self.evaluator
        test=evaluate_episodes(self.test,evaluator,include_points=False)
        return dict(algorithm=evaluator.classifier.algorithm,temperature=evaluator.classifier.temperature,
                    test_metrics=test['classification_metrics'],mixture_weight=evaluator.weight,
                    confidence_threshold=evaluator.confidence_threshold,consistency_threshold=evaluator.threshold,
                    selection=evaluator.selection,split_counts={s:sum(e.split==s for e in self.benchmark) for s in ['train','calibration','validation','test']},
                    fit_scope='Built-in synthetic training groups; uploaded evaluation CSVs are never used to fit or tune this model.')

def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        def send(self,data,kind,status=200):
            self.send_response(status)
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(data)

        def json(self,obj,status=200):
            self.send(json.dumps(obj,allow_nan=False).encode('utf-8'),'application/json; charset=utf-8',status)

        def do_GET(self):
            path=self.path.split('?',1)[0]
            if path=='/':
                self.send((ROOT/'assets'/'index.html').read_bytes(),'text/html; charset=utf-8')
            elif path in ['/assets/app.js','/assets/styles.css']:
                file=ROOT/'assets'/path.rsplit('/',1)[-1]
                self.send(file.read_bytes(),'text/javascript; charset=utf-8' if path.endswith('.js') else 'text/css; charset=utf-8')
            elif path in ['/sample','/demo']:
                self.send(state.sample.encode('utf-8'),'text/csv; charset=utf-8')
            elif path=='/metrics':
                self.json(state.status())
            elif path=='/experiments':
                file=ROOT/'results'/'metrics.json'
                if file.exists():
                    self.send(file.read_bytes(),'application/json; charset=utf-8')
                else:
                    self.json({'error':'Run python experiments/run_experiments.py to generate the full experiment report.'},404)
            elif path=='/health':
                self.json({'status':'ok','model':state.evaluator.classifier.algorithm})
            else:
                self.json({'error':'Not found'},404)

        def do_POST(self):
            if self.path not in ['/evaluate','/train']:
                return self.json({'error':'Not found'},404)
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=MAX_BYTES:
                    raise ValueError('Upload body must be between 1 byte and 8 MB.')
                text=self.rfile.read(size).decode('utf-8-sig')
                if self.path=='/evaluate':
                    evaluator=state.evaluator
                    self.json(evaluate_csv(text,evaluator))
                else:
                    request=json.loads(text)
                    if not isinstance(request,dict) or set(request)!={'algorithm'} or request['algorithm'] not in ['logistic_regression','random_forest']:
                        raise ValueError('Training request must specify algorithm: logistic_regression or random_forest.')
                    with state.lock:
                        state.evaluator=fit_evaluator(state.benchmark,request['algorithm'])
                    self.json(state.status())
            except (ValueError,UnicodeError,TypeError) as error:
                self.json({'error':str(error)},400)

    return Handler

def main():
    parser=argparse.ArgumentParser(description='Local CPU trajectory evaluation dashboard')
    parser.add_argument('--port',type=int,default=8000)
    args=parser.parse_args()
    state=AppState()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(state))
    print(f'WorldEval-TTDS ready: http://127.0.0.1:{args.port}',flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopped.',flush=True)
    finally:
        server.server_close()

if __name__=='__main__':
    main()
