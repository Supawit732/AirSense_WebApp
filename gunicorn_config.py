# Gunicorn config for production on VPS
import os

bind = "0.0.0.0:5001"
workers = 2
threads = 2
worker_class = "sync"
timeout = 120
keepalive = 5

# Logging
accesslog = "-"
errorlog = "-"
loglevel = "info"

# Run from project root so templates/ and models/ resolve correctly
chdir = os.path.dirname(os.path.abspath(__file__))
