import AVFoundation
import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import UniformTypeIdentifiers

func fail(_ message: String) -> Never {
    FileHandle.standardError.write((message + "\n").data(using: .utf8)!)
    exit(1)
}

if CommandLine.arguments.count < 4 {
    fail("usage: swift export_avfoundation_frame.swift <video> <timestamp-sec> <output-prefix>")
}

let videoURL = URL(fileURLWithPath: CommandLine.arguments[1])
guard let timestamp = Double(CommandLine.arguments[2]) else {
    fail("invalid timestamp: \(CommandLine.arguments[2])")
}
let outputPrefix = CommandLine.arguments[3]

func writeImage(_ image: CGImage, _ url: URL, _ type: UTType, _ properties: [CFString: Any]? = nil) {
    guard let destination = CGImageDestinationCreateWithURL(url as CFURL, type.identifier as CFString, 1, nil) else {
        fail("failed to create image destination: \(url.path)")
    }
    CGImageDestinationAddImage(destination, image, properties as CFDictionary?)
    if !CGImageDestinationFinalize(destination) {
        fail("failed to write image: \(url.path)")
    }
}

let asset = AVURLAsset(url: videoURL)
let generator = AVAssetImageGenerator(asset: asset)
generator.appliesPreferredTrackTransform = true
generator.requestedTimeToleranceBefore = .zero
generator.requestedTimeToleranceAfter = .zero
generator.apertureMode = .encodedPixels

var actualTime = CMTime.invalid
let requestedTime = CMTime(seconds: timestamp, preferredTimescale: 60000)
let cgImage: CGImage
do {
    cgImage = try generator.copyCGImage(at: requestedTime, actualTime: &actualTime)
} catch {
    fail("AVAssetImageGenerator failed: \(error)")
}

let prefixURL = URL(fileURLWithPath: outputPrefix)
try? FileManager.default.createDirectory(at: prefixURL.deletingLastPathComponent(), withIntermediateDirectories: true)

let sourceName = cgImage.colorSpace?.name as String? ?? "unknown"
let actualSeconds = CMTimeGetSeconds(actualTime)
print("actual_time_sec=\(actualSeconds)")
print("source_color_space=\(sourceName)")
print("bits_per_component=\(cgImage.bitsPerComponent)")
print("bits_per_pixel=\(cgImage.bitsPerPixel)")

writeImage(cgImage, URL(fileURLWithPath: outputPrefix + "_av_direct.png"), .png)

let ciImage = CIImage(cgImage: cgImage)
let sRGB = CGColorSpace(name: CGColorSpace.sRGB)!
let displayP3 = CGColorSpace(name: CGColorSpace.displayP3)!
let extendedLinearSRGB = CGColorSpace(name: CGColorSpace.extendedLinearSRGB)!

let context = CIContext(options: [
    .workingColorSpace: extendedLinearSRGB,
    .outputColorSpace: sRGB
])

if let srgbImage = context.createCGImage(ciImage, from: ciImage.extent, format: .RGBA8, colorSpace: sRGB) {
    writeImage(srgbImage, URL(fileURLWithPath: outputPrefix + "_av_srgb.png"), .png)
    writeImage(
        srgbImage,
        URL(fileURLWithPath: outputPrefix + "_av_srgb_q95.jpg"),
        .jpeg,
        [kCGImageDestinationLossyCompressionQuality: 0.95]
    )
} else {
    fail("failed to create sRGB image")
}

let p3Context = CIContext(options: [
    .workingColorSpace: extendedLinearSRGB,
    .outputColorSpace: displayP3
])
if let p3Image = p3Context.createCGImage(ciImage, from: ciImage.extent, format: .RGBA8, colorSpace: displayP3) {
    writeImage(p3Image, URL(fileURLWithPath: outputPrefix + "_av_displayp3.png"), .png)
} else {
    fail("failed to create Display P3 image")
}
