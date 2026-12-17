package com.longbridge.nsh;

import android.content.Context;
import android.view.View;

/** Compile-time stub of the NSH 0.10.0 host view. Not packaged: the runtime dex provides the class. */
public class NshView extends View {
    public NshView(Context context) { super(context); }
    public void setOpenUrlHandler(OpenUrlHandler handler) {}
    public interface OpenUrlHandler { boolean openUrl(String url); }
}
