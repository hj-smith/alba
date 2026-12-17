#import <Foundation/Foundation.h>
#include <string.h>
#include <stdlib.h>

// A path, never the bytes of a photograph, crosses this boundary.
char *alba_group_path(void) {
    @autoreleasepool {
        NSURL *url = [[NSFileManager defaultManager]
            containerURLForSecurityApplicationGroupIdentifier:@"group.com.hjsmith.alba"];
        return url ? strdup(url.fileSystemRepresentation) : NULL;
    }
}

void alba_free_path(char *path) { free(path); }
