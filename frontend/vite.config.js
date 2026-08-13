import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    // Bind every interface. Vite's default binds IPv6 `::1` only, so
    // http://127.0.0.1:5173 returns ERR_CONNECTION_REFUSED while
    // http://localhost:5173 works — which reads as "site can't be reached"
    // depending on which address you typed. `host: true` serves localhost,
    // 127.0.0.1 and the LAN IP (handy for testing the camera step on a phone).
    host: true,
    strictPort: true,
    // The backend whitelists http://localhost:5173 for CORS, so direct calls
    // work; this proxy keeps the origin identical in dev anyway, which avoids
    // preflight entirely when VITE_API_BASE is left empty.
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api/, ''),
      },
    },
  },
})
