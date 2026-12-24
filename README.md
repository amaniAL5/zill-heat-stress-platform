# Zill (ظِل): Heat-Stress Decision Support Platform

**Zill** is a web-based decision support prototype that protects people who work outdoors in Saudi Arabia from heat stress.

## The problem
Saudi Arabia bans outdoor work at midday for a fixed period every summer. That rule treats every site and every worker the same. But real heat risk depends on more than the time of day: humidity, how hard the work is, how long a worker is exposed, the environment, and whether there is shade.

## The solution
Zill replaces the fixed rule with **site- and worker-specific safety recommendations**:

- **Six-factor risk-scoring engine:** temperature, humidity, work intensity, exposure time, environment, and shade, mapped to **four action levels**.
- **Live weather data:** current conditions are pulled from the **Open-Meteo REST API** (JSON).
- **AI Lab:** an in-browser neural network that predicts the risk level, plus a **what-if lab** for comparing scenarios.
- **Supervisor dashboard:** a site risk map, worker and site registries, and **exportable CSV reports**.
- **Multilingual worker interface:** 5 languages.
- **Installable app (PWA):** works offline after the first visit when served over HTTPS.

## Tech
HTML, CSS, JavaScript, the Open-Meteo API, a Service Worker and Web App Manifest (PWA), and a Content Security Policy that limits outside connections to Open-Meteo only. Built with AI-assisted coding (ChatGPT).

## Run it
- **Locally:** open `index.html` in a browser.
- **Online:** published with GitHub Pages.

## Note
This is an academic prototype. It uses demo sign-in accounts and stores data in the browser only, so it is not a production-ready or secure system.

## Author
**Amani Alazmi**, Management Information Systems, Qassim University
[LinkedIn](https://linkedin.com/in/amani5a)
