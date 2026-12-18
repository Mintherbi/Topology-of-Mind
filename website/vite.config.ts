import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const visitorTarget = 'http://127.0.0.1:8010';

export default defineConfig(({ command, mode }) => ({
  plugins: [react()],
  base: './',
  server: {
    port: 5173,
    strictPort: false,
    proxy: command === 'serve' && mode === 'jetson' ? {
      '^/api/visitor/(model|edit)$': {
        target: visitorTarget,
        changeOrigin: true,
        configure(proxy) {
          proxy.on('proxyReq', (outgoing, incoming) => {
            if (incoming.headers.origin === `http://${incoming.headers.host}` &&
                /^((127\.0\.0\.1)|localhost):\d+$/.test(incoming.headers.host ?? '')) {
              outgoing.setHeader('Origin', 'https://topologyofmind.com');
            }
          });
        }
      }
    } : undefined
  }
}));