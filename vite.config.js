import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Bind to 0.0.0.0 so Vite automatically listens on your current Wi-Fi IP (e.g. 10.131.81.57)
// as well as localhost, preventing EADDRNOTAVAIL when your hotspot IP changes.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: "0.0.0.0",
    port: 5173,
    strictPort: true,
  },
  preview: {
    host: "0.0.0.0",
    port: 5173,
    strictPort: true,
  },
});
