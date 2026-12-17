package com.hjsmith.alba.bridge;

import android.app.Activity;
import android.app.Application;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.view.View;
import android.view.ViewGroup;
import com.longbridge.nsh.NshView;

/**
 * Capture is not exported. Since Android 14 an implicit VIEW intent from the app itself no longer
 * reaches a non-exported activity, so the NSH host's default openUrl cannot open it. This hooks the
 * host view's public OpenUrlHandler: alba-camera://capture becomes an explicit intent to Capture,
 * every other URL is opened as before with an implicit VIEW intent.
 */
final class CameraRoute implements Application.ActivityLifecycleCallbacks, NshView.OpenUrlHandler {
    private Activity current;

    static void install(Application app) {
        app.registerActivityLifecycleCallbacks(new CameraRoute());
    }

    @Override public boolean openUrl(String url) {
        Activity activity = current;
        if (activity == null) return false;
        try {
            if (url.startsWith("alba-camera://capture")) {
                activity.startActivity(new Intent(activity, Capture.class));
            } else {
                activity.startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(url)));
            }
            return true;
        } catch (RuntimeException e) {
            return false;
        }
    }

    private static NshView find(View view) {
        if (view instanceof NshView) return (NshView) view;
        if (view instanceof ViewGroup) {
            ViewGroup group = (ViewGroup) view;
            for (int i = 0; i < group.getChildCount(); i++) {
                NshView found = find(group.getChildAt(i));
                if (found != null) return found;
            }
        }
        return null;
    }

    @Override public void onActivityResumed(Activity activity) {
        if (activity instanceof Capture) return;
        NshView view = find(activity.getWindow().getDecorView());
        if (view == null) return;
        current = activity;
        view.setOpenUrlHandler(this);
    }

    @Override public void onActivityDestroyed(Activity activity) {
        if (current == activity) current = null;
    }

    @Override public void onActivityCreated(Activity activity, Bundle state) {}
    @Override public void onActivityStarted(Activity activity) {}
    @Override public void onActivityPaused(Activity activity) {}
    @Override public void onActivityStopped(Activity activity) {}
    @Override public void onActivitySaveInstanceState(Activity activity, Bundle state) {}
}
