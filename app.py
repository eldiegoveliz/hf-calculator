"""
HF Simulator — Flask Backend
=============================
Maneja parámetros extendidos: sector tolerance, turnover penalty, TCA,
factor exposure control, backtest toggle.
Usa threading para procesos largos con timeout.
"""

import os
import threading
import uuid
from flask import Flask, request, jsonify, Response

from hf_sim import generar_reporte

app = Flask(__name__)

# Store async results
_RESULTS = {}
_LOCK = threading.Lock()

# Botón fijo "← Recalcular" en el reporte
_BACK_BTN = """
<div style="position:fixed;top:1.25rem;right:1.5rem;z-index:9999;">
  <a href="/" style="
    font-family:'Space Grotesk',system-ui,sans-serif;
    font-size:0.62rem;
    letter-spacing:0.2em;
    text-transform:uppercase;
    color:#a3a3a3;
    text-decoration:none;
    border:1px solid #222;
    padding:0.45rem 0.9rem;
    background:#050505;
    transition:color 0.2s,border-color 0.2s;
    display:inline-block;
  "
  onmouseover="this.style.color='#f5f5f5';this.style.borderColor='#555'"
  onmouseout="this.style.color='#a3a3a3';this.style.borderColor='#222'"
  >← Recalcular</a>
</div>
"""


def _run_report(job_id: str, params: dict):
    """Worker thread: ejecuta generar_reporte y guarda resultado."""
    try:
        html = generar_reporte(**params)
        html = html.replace('<body>', '<body>' + _BACK_BTN, 1)
        with _LOCK:
            _RESULTS[job_id] = {'status': 'done', 'html': html}
    except Exception as e:
        with _LOCK:
            _RESULTS[job_id] = {'status': 'error', 'html': f"<h1>Error crítico</h1><p>{str(e)}</p>"}


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        try:
            # ── Parse basic params ──
            beta_tol = float(request.form.get('beta_tol', 0.1))
            max_long = float(request.form.get('max_long', 0.30))
            max_short = float(request.form.get('max_short', 0.05))
            tau = float(request.form.get('tau', 0.20))

            rf_input = request.form.get('rf', '').strip()
            rf_rate = float(rf_input) if rf_input else None

            # ── Parse extended params ──
            sector_tol = float(request.form.get('sector_tol', 0.10))
            turnover_penalty = float(request.form.get('turnover_penalty', 0.001))
            tca_bps = float(request.form.get('tca_bps', 15))
            leverage_target = float(request.form.get('leverage_target', 1.3))
            run_backtest = request.form.get('run_backtest', 'on') == 'on'
            n_walks = int(request.form.get('n_walks', 4))

            # ── Parse tickers ──
            tickers_form = request.form.getlist('ticker[]')
            positions_form = request.form.getlist('position[]')
            targets_form = request.form.getlist('target[]')

            tickers_limpios = []
            dict_posiciones = {}
            dict_targets = {}

            for t, p, tgt in zip(tickers_form, positions_form, targets_form):
                t = t.strip().upper()
                if not t:
                    continue
                tickers_limpios.append(t)
                dict_posiciones[t] = p
                try:
                    val = float(tgt)
                    if val > 0:
                        dict_targets[t] = val
                except ValueError:
                    pass

            if not tickers_limpios:
                return "<h1>Error</h1><p>No ingresaste ningún ticker válido.</p>"

            # ── Check if async requested ──
            use_async = request.form.get('async_mode', 'off') == 'on'

            params = dict(
                tickers=tickers_limpios,
                positions=dict_posiciones,
                target_prices=dict_targets,
                benchmark='SPY',
                beta_tolerance=beta_tol,
                max_long=max_long,
                max_short=max_short,
                tau=tau,
                rf_rate=rf_rate,
                sector_tolerance=sector_tol,
                turnover_penalty=turnover_penalty,
                tca_bps=tca_bps,
                leverage_target=leverage_target,
                run_backtest=run_backtest,
                n_walks=n_walks,
            )

            if use_async:
                job_id = str(uuid.uuid4())[:8]
                with _LOCK:
                    _RESULTS[job_id] = {'status': 'running', 'html': ''}
                t = threading.Thread(target=_run_report, args=(job_id, params))
                t.start()
                # Return polling page
                return _async_page(job_id)
            else:
                html_reporte = generar_reporte(**params)
                html_reporte = html_reporte.replace('<body>', '<body>' + _BACK_BTN, 1)
                return html_reporte

        except Exception as e:
            return f"<h1>Error crítico</h1><p>{str(e)}</p>"

    # GET → serve index.html
    base_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_dir, 'index.html'), 'r', encoding='utf-8') as f:
        return f.read()


@app.route('/status/<job_id>')
def job_status(job_id):
    """API endpoint para polling async."""
    with _LOCK:
        job = _RESULTS.get(job_id)
    if not job:
        return jsonify({'status': 'not_found'}), 404
    if job['status'] == 'running':
        return jsonify({'status': 'running'})
    return jsonify({'status': job['status']})


@app.route('/result/<job_id>')
def job_result(job_id):
    """Devuelve el HTML del reporte cuando está listo."""
    with _LOCK:
        job = _RESULTS.get(job_id)
    if not job or job['status'] == 'running':
        return "<h1>Procesando...</h1><p>Recarga en unos segundos.</p>"
    html = job['html']
    # Clean up
    with _LOCK:
        _RESULTS.pop(job_id, None)
    return html


def _async_page(job_id: str) -> str:
    """Página de espera con polling automático."""
    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>Procesando...</title>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
  body {{
    background: #050505; color: #f5f5f5;
    font-family: "Space Grotesk", system-ui, sans-serif;
    display: flex; align-items: center; justify-content: center;
    min-height: 100vh; margin: 0;
  }}
  .container {{ text-align: center; }}
  .title {{
    font-size: 0.75rem; letter-spacing: 0.25em; text-transform: uppercase;
    color: #a3a3a3; animation: pulse 1.5s ease-in-out infinite;
  }}
  .sub {{ font-size: 0.6rem; color: #333; margin-top: 0.5rem; letter-spacing: 0.1em; }}
  @keyframes pulse {{ 0%,100%{{opacity:.3}} 50%{{opacity:1}} }}
</style>
</head>
<body>
  <div class="container">
    <div class="title" id="msg">Procesando portafolio — PCA + CVXPY + Walk-Forward</div>
    <div class="sub">Job ID: {job_id}</div>
  </div>
  <script>
    const jobId = "{job_id}";
    const poll = setInterval(async () => {{
      try {{
        const res = await fetch(`/status/${{jobId}}`);
        const data = await res.json();
        if (data.status !== 'running') {{
          clearInterval(poll);
          window.location.href = `/result/${{jobId}}`;
        }}
      }} catch(e) {{}}
    }}, 2000);
  </script>
</body>
</html>"""


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
