import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Laptop Wi-Fi IP (same network as the ESP32 hotspot)
const HOST_IP = "10.118.41.57";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: HOST_IP,
    port: 5173,
    strictPort: true,
  },
  preview: {
    host: HOST_IP,
    port: 5173,
    strictPort: true,
  },
});
