package com.hjsmith.alba.bridge;

import android.app.Activity;
import android.content.ClipData;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import java.io.File;
import java.util.UUID;

/** Delegate capture to the system camera, granting access to a single private file. */
public final class Capture extends Activity {
    private String name;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        if (state != null) {
            name = state.getString("name");
            return;
        }
        name = UUID.randomUUID() + ".jpg";
        Uri uri = Uri.parse("content://" + getPackageName() + ".capture/" + name);
        Intent camera = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        camera.putExtra(MediaStore.EXTRA_OUTPUT, uri);
        camera.setClipData(ClipData.newRawUri("photo", uri));
        camera.addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION | Intent.FLAG_GRANT_READ_URI_PERMISSION);
        try {
            startActivityForResult(camera, 1);
        } catch (RuntimeException e) {
            back("camera");
        }
    }

    @Override protected void onSaveInstanceState(Bundle state) {
        state.putString("name", name);
        super.onSaveInstanceState(state);
    }

    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        File photo = new File(getCacheDir(), name);
        if (result != RESULT_OK) {
            photo.delete();
            finish();
            return;
        }
        File dir = new File(getFilesDir(), "nsh/" + getPackageName() + "/incoming");
        dir.mkdirs();
        back(photo.length() > 0 && photo.renameTo(new File(dir, name)) ? "" : "write");
    }

    private void back(String error) {
        startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse("alba://share?error=" + error))
            .setPackage(getPackageName()).addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP));
        finish();
    }
}
