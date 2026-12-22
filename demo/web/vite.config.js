// ###
import { defineConfig } from 'vite';
import { VitePWA } from 'vite-plugin-pwa';

const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

export default defineConfig({
  base: '/',
  server: { headers: isolation, host: true },
  preview: { headers: isolation, host: true },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  worker: { format: 'es' },
  build: { target: 'es2022', chunkSizeWarningLimit: 2000 },
  test: { environment: 'node', include: ['src/**/*.test.js'] },
  plugins: [
    VitePWA({
      registerType: 'autoUpdate',
      injectRegister: false,
      includeAssets: ['icons/*.png', 'icons/*.svg'],
      manifest: {
        // ###
        name: 'Who Is Helloing?',
        short_name: 'Who Is Helloing?',
        description: 'On-device check of whether a voice is real or synthetic.',
        start_url: './',
        scope: './',
        display: 'standalone',
        // ###
        background_color: '#fefae0',
        theme_color: '#fefae0',
        icons: [
          { src: 'icons/icon-192.png', sizes: '192x192', type: 'image/png' },
          { src: 'icons/icon-512.png', sizes: '512x512', type: 'image/png' },
          { src: 'icons/icon-512-maskable.png', sizes: '512x512', type: 'image/png', purpose: 'maskable' },
        ],
      },
      workbox: {
        // ###
        globPatterns: ['**/*.{js,css,html,png,svg,webmanifest,json,onnx,wasm,woff2}'],
        // ###
        globIgnores: ['**/eruda-*'],
        // ###
        maximumFileSizeToCacheInBytes: 40 * 1024 * 1024,
        cleanupOutdatedCaches: true,
        navigateFallback: 'index.html',
        navigateFallbackDenylist: [/^\/models\//, /^\/debug\//],
      },
    }),
  ],
});
