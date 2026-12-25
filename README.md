# Orthant Quant Lab — Offline Android APK Project

100% offline Android WebView wrapper with zero external dependencies and zero permissions (`INTERNET` is not even needed). All 4 models run locally in plain JavaScript inside `app/src/main/assets/www/`.

## Build the `.apk` automatically with GitHub Actions (no Android Studio needed)

1. Unzip this folder and push its contents to a new GitHub repository (public or private).
2. Open the repository's **Actions** tab — the **Build Android APK** workflow runs automatically on every push to `main`/`master` (or click **Run workflow**).
3. When it finishes (~1–2 minutes), download the **`orthant-quant-lab-debug-apk`** artifact and install `app-debug.apk` on your Android phone.

## Build locally with Gradle

If you have JDK 17, Android SDK 34, and Gradle 8.7 installed:

```bash
gradle --no-daemon assembleDebug
# Output: app/build/outputs/apk/debug/app-debug.apk
```

## Preview in any browser

Open `app/src/main/assets/www/index.html` directly in Chrome, Firefox, or Safari.
