@echo off
title Webtoon AI - FLUX 3 Klein login
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\flux3-login.ps1"
