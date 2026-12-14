import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

export default defineConfig({
  plugins: [react()],
  // `npm run dev` shows the page from here with the data of a running service.
  server: { host: '0.0.0.0', port: 5173, proxy: { '/api': process.env.LAB_API ?? 'http://127.0.0.1:8890' } },
  test: { environment: 'jsdom', include: ['tests/**/*.test.tsx', 'tests/**/*.test.ts'] },
})
