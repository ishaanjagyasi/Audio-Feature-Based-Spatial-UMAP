#!/usr/bin/env python3
"""Simple HTTP server with correct MIME types for WASM files."""
import http.server
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

handler = http.server.SimpleHTTPRequestHandler
handler.extensions_map.update({
    '.wasm': 'application/wasm',
    '.gzipped': 'application/octet-stream',
})

server = http.server.HTTPServer(('localhost', 8080), handler)
print('Serving frontend at http://localhost:8080')
print('Press Ctrl+C to stop')
server.serve_forever()
