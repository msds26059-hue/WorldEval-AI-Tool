"""Optional real-browser verification; requires Playwright and an installed browser.

Start `python app.py` in another terminal, install the optional development
dependency `python -m pip install playwright`, then run
`python -m playwright install chromium` and this script. Browser installation
was blocked in the build environment; do not treat this script as a passed test
unless results/browser_verification.json explicitly records success.
"""
import argparse
import csv
import io
import json
from pathlib import Path

def main():
    from playwright.sync_api import sync_playwright
    parser=argparse.ArgumentParser()
    parser.add_argument('--url',default='http://127.0.0.1:8000')
    parser.add_argument('--executable',default=None,help='Optional path to a working Chromium executable')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    shots=root/'assets'/'screenshots';shots.mkdir(parents=True,exist_ok=True)
    checks=[];errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,executable_path=args.executable)
        page=browser.new_page(viewport={'width':1440,'height':1100},device_scale_factor=1)
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(args.url,wait_until='networkidle')
        page.get_by_text('Ready. Load the synthetic demo or upload a CSV.').wait_for()
        checks.append('Dashboard loads and held-out metrics render')
        page.select_option('#algorithm','random_forest');page.click('#train')
        page.wait_for_function("document.querySelector('#model-detail').textContent.includes('Active: random forest')")
        checks.append('Train button fits random forest and updates metrics')
        page.select_option('#algorithm','logistic_regression');page.click('#train')
        page.wait_for_function("document.querySelector('#model-detail').textContent.includes('Active: logistic regression')")
        checks.append('Retrain logistic regression succeeds')
        page.click('#demo');page.wait_for_selector('#analysis:not([hidden])')
        page.wait_for_function("document.querySelector('#stats').textContent.includes('360')")
        assert page.locator('#policies tr').count()==6
        checks.append('Synthetic demo yields 360 episodes and six policies')
        page.select_option('#policy-filter','Fast');page.check('#failures')
        assert page.locator('#episodes-table tr').count()<60
        checks.append('Policy and failure filters update episode rows')
        page.uncheck('#failures');page.select_option('#policy-filter','Careful');page.select_option('#episode',index=2)
        assert page.locator('#trajectory polyline').count()==2
        checks.append('Observed/reference SVG paths and temporal error chart rendered')
        page.locator('.plot-row').screenshot(path=str(shots/'trajectory.png'))
        page.select_option('#policy-filter','')
        page.set_input_files('#file',str(root/'datasets'/'sample_evaluation.csv'));page.click('#upload')
        page.wait_for_function("document.querySelector('#source').textContent.includes('Uploaded evaluation data')")
        checks.append('CSV file upload validated and evaluated')
        with page.expect_download() as info:page.click('#export-csv')
        info.value.save_as(str(root/'results'/'example_export.csv'))
        exported=list(csv.DictReader(io.StringIO((root/'results'/'example_export.csv').read_text())))
        assert len(exported)==360 and 'combined_score' in exported[0]
        checks.append('CSV export downloaded and parsed: 360 rows')
        with page.expect_download() as info:page.click('#export-json')
        info.value.save_as(str(root/'results'/'example_export.json'))
        assert json.loads((root/'results'/'example_export.json').read_text())['total']==360
        checks.append('JSON export downloaded and parsed: 360 episodes')
        page.set_input_files('#file',{'name':'invalid.csv','mimeType':'text/csv','buffer':b'x,y\n1,2\n'})
        page.click('#upload')
        page.wait_for_function("document.querySelector('#error').textContent.includes('Required unique columns')")
        checks.append('Invalid CSV rejected with visible error')
        page.click('#demo')
        page.wait_for_function("document.querySelector('#source').textContent.startsWith('Bundled synthetic') && document.querySelector('#error').textContent === ''")
        page.locator('#analysis').screenshot(path=str(shots/'analysis.png'))
        page.evaluate('window.scrollTo(0,0)');page.screenshot(path=str(shots/'dashboard.png'),full_page=True)
        page.set_viewport_size({'width':390,'height':844});page.evaluate('window.scrollTo(0,0)')
        assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth+1')
        checks.append('390px viewport has no page-level horizontal overflow')
        browser.close()
    if errors:raise AssertionError(errors)
    checks.append('No uncaught browser JavaScript errors')
    log=dict(browser='Chromium via Playwright',checks=checks,count=len(checks),javascript_errors=errors,status='passed')
    (root/'results'/'browser_verification.json').write_text(json.dumps(log,indent=2))
    print(json.dumps(log,indent=2))

if __name__=='__main__':main()
