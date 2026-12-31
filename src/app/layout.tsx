import type { Metadata } from 'next';
import { IBM_Plex_Mono, IBM_Plex_Sans } from 'next/font/google';
import './globals.css';

const plexSans = IBM_Plex_Sans({
  subsets: ['latin'],
  weight: ['400', '500', '600', '700'],
  variable: '--font-plex-sans',
  display: 'swap',
});

const plexMono = IBM_Plex_Mono({
  subsets: ['latin'],
  weight: ['400', '500', '600'],
  variable: '--font-plex-mono',
  display: 'swap',
});

export const metadata: Metadata = {
  title: 'QuantPulse — Intraday Quantitative Research & Execution Desk',
  description:
    'Real-time quantitative equity, ETF, and crypto research terminal with multi-horizon walk-forward forecasting, Kalman state-space tracking, VWAP bands, BVC/VPIN order flow, Triple-Barrier backtesting, and Half-Kelly risk sizing.',
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${plexSans.variable} ${plexMono.variable} dark`}>
      <body className="bg-[#0B0C0E] text-[#ECEEF2] antialiased selection:bg-[#2A2F3A] selection:text-white">
        {children}
      </body>
    </html>
  );
}
