# config.py
TAU = 0.2
BENCHMARK = 'SPY'

# Lista de tickers a procesar
TICKERS = ['GOVZ', 'TIP', 'XBI', 'PLTR', 'TSLA', 'NVDA', 'QCLS', 'BLNE', 'ABVX', 'SRPT', 'KOD', 'OCUL', 'SPRB', 'QURE', 'NKTR', 'SLNO', 'SLV', 'GLD', 'IONQ', 'RGTI', 'QBTS', 'BTQ', 'APO', 'RDDT', 'KKR', 'OWL', 'CAPR', 'ALDX', 'SLS']

# 'L' para Largo (0% a 30%), 'S' para Corto (-5% a 0%)
POSITIONS = {
    'GOVZ': 'L',
    'TIP': 'L',
    'XBI': 'S',
    'PLTR': 'L',
    'TSLA': 'S',
    'NVDA': 'S',
    'QCLS': 'L', 
    'BLNE': 'L', 
    'ABVX': 'L', 
    'SRPT': 'L', 
    'KOD': 'L', 
    'OCUL': 'L', 
    'SPRB': 'L', 
    'QURE': 'L', 
    'NKTR': 'L', 
    'SLNO': 'L', 
    'SLV': 'L', 
    'GLD': 'L', 
    'IONQ': 'S', 
    'RGTI': 'S', 
    'QBTS': 'S', 
    'BTQ': 'S', 
    'APO': 'S', 
    'RDDT': 'S', 
    'KKR': 'S', 
    'OWL': 'S', 
    'CAPR': 'S', 
    'ALDX': 'S', 
    'SLS': 'S'
}

# Precios objetivos para Black-Litterman. Si no hay, no lo pongas.
TARGET_PRICES = {
    'ABVX': 290.0,
    'SRPT': 80.0,
    'BLNE': 7.0,
    'SPRB': 250,
    'QURE': 70,
    'NKTR': 150,
    'SLNO': 100,
    'KOD': 38,
    'OCUL': 20,
    'IONQ': 5,
    'RGTI': 2.5,
    'QBTS': 0,
    'BTQ': 0,
    'APO': 60,
    'KKR': 50,
    'OWL': 5,
    'CAPR': 1,
    'ALDX': 1,
    'SLS': 1,
}
