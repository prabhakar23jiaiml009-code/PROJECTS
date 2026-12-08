import { MetadataRoute } from 'next'

export default function manifest(): MetadataRoute.Manifest {
  return {
    name: 'MediQueue App',
    short_name: 'MediQueue',
    description: 'Smart OPD Queue & Token Management System',
    start_url: '/',
    display: 'standalone',
    background_color: '#ffffff',
    theme_color: '#2563eb',
    icons: [
      {
        src: 'https://cdn-icons-png.flaticon.com/512/3063/3063176.png',
        sizes: '192x192',
        type: 'image/png',
      },
      {
        src: 'https://cdn-icons-png.flaticon.com/512/3063/3063176.png',
        sizes: '512x512',
        type: 'image/png',
      },
    ],
  }
}