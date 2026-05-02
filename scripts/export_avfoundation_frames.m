#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreImage/CoreImage.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <math.h>

static void Fail(NSString *message) {
    fprintf(stderr, "%s\n", [message UTF8String]);
    exit(1);
}

static NSString *ArgValue(NSArray<NSString *> *args, NSString *flag) {
    NSUInteger index = [args indexOfObject:flag];
    if (index == NSNotFound || index + 1 >= [args count]) {
        return nil;
    }
    return args[index + 1];
}

static BOOL BoolArg(NSArray<NSString *> *args, NSString *flag, BOOL defaultValue) {
    NSString *value = ArgValue(args, flag);
    if (value == nil) {
        return defaultValue;
    }
    NSString *lower = [value lowercaseString];
    return [@[@"1", @"true", @"yes", @"on"] containsObject:lower];
}

static NSArray<NSString *> *SplitList(NSString *value) {
    if (value == nil || [value length] == 0) {
        return @[];
    }
    NSMutableArray<NSString *> *items = [NSMutableArray array];
    for (NSString *part in [value componentsSeparatedByString:@","]) {
        NSString *trimmed = [part stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
        if ([trimmed length] > 0) {
            [items addObject:trimmed];
        }
    }
    return items;
}

static NSString *ImageTypeIdentifier(NSString *format) {
    NSString *lower = [[format lowercaseString] stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if ([lower isEqualToString:@"jpg"] || [lower isEqualToString:@"jpeg"]) {
        return UTTypeJPEG.identifier;
    }
    if ([lower isEqualToString:@"tif"] || [lower isEqualToString:@"tiff"]) {
        return UTTypeTIFF.identifier;
    }
    return UTTypePNG.identifier;
}

static NSString *ImageExtension(NSString *format) {
    NSString *lower = [[format lowercaseString] stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if ([lower isEqualToString:@"jpeg"]) {
        return @"jpg";
    }
    if ([lower isEqualToString:@"tif"]) {
        return @"tiff";
    }
    if ([lower length] == 0) {
        return @"png";
    }
    return lower;
}

static void WriteImage(CGImageRef image, NSURL *url, NSString *typeIdentifier) {
    CGImageDestinationRef destination = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (__bridge CFStringRef)typeIdentifier, 1, nil);
    if (destination == nil) {
        Fail([NSString stringWithFormat:@"failed to create image destination: %@", [url path]]);
    }
    NSDictionary *properties = nil;
    if ([typeIdentifier isEqualToString:UTTypeJPEG.identifier]) {
        properties = @{(__bridge NSString *)kCGImageDestinationLossyCompressionQuality: @0.95};
    }
    CGImageDestinationAddImage(destination, image, (__bridge CFDictionaryRef)properties);
    if (!CGImageDestinationFinalize(destination)) {
        CFRelease(destination);
        Fail([NSString stringWithFormat:@"failed to write image: %@", [url path]]);
    }
    CFRelease(destination);
}

static NSString *JSONNumber(double value) {
    if (!isfinite(value)) {
        return @"null";
    }
    return [NSString stringWithFormat:@"%.9g", value];
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        NSMutableArray<NSString *> *args = [NSMutableArray array];
        for (int i = 1; i < argc; i++) {
            [args addObject:[NSString stringWithUTF8String:argv[i]]];
        }

        NSString *videoArg = ArgValue(args, @"--video");
        NSString *outputArg = ArgValue(args, @"--output-dir");
        NSString *timesArg = ArgValue(args, @"--frame-times-sec");
        if (videoArg == nil || outputArg == nil || timesArg == nil) {
            Fail(@"usage: export_avfoundation_frames --video <MOV> --output-dir <DIR> --frame-times-sec <sec[,sec...]> [--event-indices <id[,id...]>] [--preserve-orientation true|false] [--tone-map-hdr true|false] [--output-format png|jpg|tiff]");
        }

        BOOL preserveOrientation = BoolArg(args, @"--preserve-orientation", YES);
        BOOL toneMapHDR = BoolArg(args, @"--tone-map-hdr", YES);
        NSString *format = ImageExtension(ArgValue(args, @"--output-format") ?: @"png");
        NSString *typeIdentifier = ImageTypeIdentifier(format);
        NSArray<NSString *> *timeValues = SplitList(timesArg);
        NSArray<NSString *> *eventValues = SplitList(ArgValue(args, @"--event-indices"));
        if ([timeValues count] == 0) {
            Fail(@"--frame-times-sec did not contain any timestamps");
        }

        NSURL *videoURL = [NSURL fileURLWithPath:videoArg];
        NSURL *outputURL = [NSURL fileURLWithPath:outputArg];
        NSError *error = nil;
        if (![[NSFileManager defaultManager] createDirectoryAtURL:outputURL withIntermediateDirectories:YES attributes:nil error:&error]) {
            Fail([NSString stringWithFormat:@"failed to create output directory: %@", error]);
        }

        AVURLAsset *asset = [AVURLAsset URLAssetWithURL:videoURL options:nil];
        AVAssetTrack *track = [[asset tracksWithMediaType:AVMediaTypeVideo] firstObject];
        AVAssetImageGenerator *generator = [[AVAssetImageGenerator alloc] initWithAsset:asset];
        generator.appliesPreferredTrackTransform = preserveOrientation;
        generator.requestedTimeToleranceBefore = kCMTimeZero;
        generator.requestedTimeToleranceAfter = kCMTimeZero;
        generator.apertureMode = AVAssetImageGeneratorApertureModeEncodedPixels;

        CGColorSpaceRef sRGB = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGColorSpaceRef extendedLinearSRGB = CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearSRGB);
        CIContext *context = nil;
        if (toneMapHDR) {
            context = [CIContext contextWithOptions:@{
                kCIContextWorkingColorSpace: (__bridge id)extendedLinearSRGB,
                kCIContextOutputColorSpace: (__bridge id)sRGB
            }];
        }

        NSString *manifestName = toneMapHDR ? @"avfoundation_srgb_manifest.csv" : @"avfoundation_direct_manifest.csv";
        NSURL *manifestURL = [outputURL URLByAppendingPathComponent:manifestName];
        NSMutableString *manifest = [NSMutableString stringWithString:@"event_index,requested_time_sec,actual_time_sec,output_path\n"];

        if (track != nil) {
            CGAffineTransform transform = track.preferredTransform;
            CGSize naturalSize = track.naturalSize;
            double durationSec = CMTimeGetSeconds(asset.duration);
            double minFrameDurationSec = CMTimeGetSeconds(track.minFrameDuration);
            NSString *metadata = [NSString stringWithFormat:
                @"{\n"
                 "  \"duration_sec\": %@,\n"
                 "  \"natural_width\": %@,\n"
                 "  \"natural_height\": %@,\n"
                 "  \"nominal_frame_rate\": %@,\n"
                 "  \"min_frame_duration_sec\": %@,\n"
                 "  \"preferred_transform\": {\"a\": %@, \"b\": %@, \"c\": %@, \"d\": %@, \"tx\": %@, \"ty\": %@},\n"
                 "  \"applies_preferred_track_transform\": %@\n"
                 "}\n",
                JSONNumber(durationSec),
                JSONNumber(naturalSize.width),
                JSONNumber(naturalSize.height),
                JSONNumber(track.nominalFrameRate),
                JSONNumber(minFrameDurationSec),
                JSONNumber(transform.a),
                JSONNumber(transform.b),
                JSONNumber(transform.c),
                JSONNumber(transform.d),
                JSONNumber(transform.tx),
                JSONNumber(transform.ty),
                preserveOrientation ? @"true" : @"false"
            ];
            NSURL *metadataURL = [outputURL URLByAppendingPathComponent:@"avfoundation_metadata.json"];
            if (![metadata writeToURL:metadataURL atomically:YES encoding:NSUTF8StringEncoding error:&error]) {
                Fail([NSString stringWithFormat:@"failed to write AVFoundation metadata: %@", error]);
            }
        }

        for (NSUInteger i = 0; i < [timeValues count]; i++) {
            double timestamp = [timeValues[i] doubleValue];
            NSInteger eventIndex = (i < [eventValues count]) ? [eventValues[i] integerValue] : (NSInteger)i + 1;
            CMTime requestedTime = CMTimeMakeWithSeconds(timestamp, 60000);
            CMTime actualTime = kCMTimeInvalid;

            CGImageRef cgImage = [generator copyCGImageAtTime:requestedTime actualTime:&actualTime error:&error];
            if (cgImage == nil) {
                Fail([NSString stringWithFormat:@"AVAssetImageGenerator failed at %.6fs: %@", timestamp, error]);
            }

            CGImageRef outputImage = cgImage;
            if (toneMapHDR) {
                CIImage *ciImage = [CIImage imageWithCGImage:cgImage];
                outputImage = [context createCGImage:ciImage fromRect:[ciImage extent] format:kCIFormatRGBA8 colorSpace:sRGB];
                CGImageRelease(cgImage);
                if (outputImage == nil) {
                    Fail([NSString stringWithFormat:@"failed to render sRGB image at %.6fs", timestamp]);
                }
            }

            NSString *fileName = [NSString stringWithFormat:@"event_%04ld.%@", (long)eventIndex, format];
            NSURL *frameURL = [outputURL URLByAppendingPathComponent:fileName];
            WriteImage(outputImage, frameURL, typeIdentifier);
            double actualSeconds = CMTimeGetSeconds(actualTime);
            [manifest appendFormat:@"%ld,%.6f,%.6f,%@\n", (long)eventIndex, timestamp, actualSeconds, [frameURL path]];
            printf("%ld,%.6f,%.6f,%s\n", (long)eventIndex, timestamp, actualSeconds, [[frameURL path] UTF8String]);
            CGImageRelease(outputImage);
        }

        if (![manifest writeToURL:manifestURL atomically:YES encoding:NSUTF8StringEncoding error:&error]) {
            Fail([NSString stringWithFormat:@"failed to write manifest: %@", error]);
        }
        printf("manifest=%s\n", [[manifestURL path] UTF8String]);

        if (sRGB != nil) {
            CGColorSpaceRelease(sRGB);
        }
        if (extendedLinearSRGB != nil) {
            CGColorSpaceRelease(extendedLinearSRGB);
        }
    }
    return 0;
}
