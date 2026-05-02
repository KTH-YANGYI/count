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

func value(after flag: String, in args: [String]) -> String? {
    guard let index = args.firstIndex(of: flag), index + 1 < args.count else {
        return nil
    }
    return args[index + 1]
}

let args = Array(CommandLine.arguments.dropFirst())
guard let videoArg = value(after: "--video", in: args),
      let csvArg = value(after: "--events-csv", in: args),
      let outputArg = value(after: "--output-dir", in: args) else {
    fail("""
    usage: swift export_avfoundation_frames.swift \
      --video <MOV> --events-csv <CSV> --output-dir <DIR> \
      [--limit N] [--timestamp-column timestamp_sec] [--event-index-column event_index]
    """)
}

let timestampColumn = value(after: "--timestamp-column", in: args) ?? "timestamp_sec"
let eventIndexColumn = value(after: "--event-index-column", in: args) ?? "event_index"
let limit = Int(value(after: "--limit", in: args) ?? "0") ?? 0

let videoURL = URL(fileURLWithPath: videoArg)
let csvURL = URL(fileURLWithPath: csvArg)
let outputURL = URL(fileURLWithPath: outputArg)
try FileManager.default.createDirectory(at: outputURL, withIntermediateDirectories: true)

func splitCSVLine(_ line: String) -> [String] {
    var fields: [String] = []
    var current = ""
    var inQuotes = false
    var iterator = line.makeIterator()
    while let character = iterator.next() {
        if character == "\"" {
            if inQuotes, let next = iterator.next() {
                if next == "\"" {
                    current.append("\"")
                } else {
                    inQuotes = false
                    if next == "," {
                        fields.append(current)
                        current = ""
                    } else {
                        current.append(next)
                    }
                }
            } else {
                inQuotes.toggle()
            }
        } else if character == "," && !inQuotes {
            fields.append(current)
            current = ""
        } else {
            current.append(character)
        }
    }
    fields.append(current)
    return fields
}

func writeImage(_ image: CGImage, _ url: URL, _ type: UTType, _ properties: [CFString: Any]? = nil) {
    guard let destination = CGImageDestinationCreateWithURL(url as CFURL, type.identifier as CFString, 1, nil) else {
        fail("failed to create image destination: \(url.path)")
    }
    CGImageDestinationAddImage(destination, image, properties as CFDictionary?)
    if !CGImageDestinationFinalize(destination) {
        fail("failed to write image: \(url.path)")
    }
}

let csvText = try String(contentsOf: csvURL, encoding: .utf8)
let lines = csvText.split(whereSeparator: \.isNewline).map(String.init)
guard let headerLine = lines.first else {
    fail("empty CSV: \(csvURL.path)")
}
let headers = splitCSVLine(headerLine)
guard let eventIndexPosition = headers.firstIndex(of: eventIndexColumn) else {
    fail("CSV column not found: \(eventIndexColumn)")
}
guard let timestampPosition = headers.firstIndex(of: timestampColumn) else {
    fail("CSV column not found: \(timestampColumn)")
}

let asset = AVURLAsset(url: videoURL)
let generator = AVAssetImageGenerator(asset: asset)
generator.appliesPreferredTrackTransform = true
generator.requestedTimeToleranceBefore = .zero
generator.requestedTimeToleranceAfter = .zero
generator.apertureMode = .encodedPixels

let sRGB = CGColorSpace(name: CGColorSpace.sRGB)!
let extendedLinearSRGB = CGColorSpace(name: CGColorSpace.extendedLinearSRGB)!
let context = CIContext(options: [
    .workingColorSpace: extendedLinearSRGB,
    .outputColorSpace: sRGB
])

let manifestURL = outputURL.appendingPathComponent("avfoundation_srgb_manifest.csv")
var manifest = "event_index,timestamp_sec,actual_time_sec,output_path\n"
var renderedCount = 0

for line in lines.dropFirst() {
    if limit > 0 && renderedCount >= limit {
        break
    }
    let fields = splitCSVLine(line)
    if fields.count <= max(eventIndexPosition, timestampPosition) {
        continue
    }
    guard let eventIndex = Int(fields[eventIndexPosition]),
          let timestamp = Double(fields[timestampPosition]) else {
        continue
    }

    let requestedTime = CMTime(seconds: timestamp, preferredTimescale: 60000)
    var actualTime = CMTime.invalid
    let cgImage: CGImage
    do {
        cgImage = try generator.copyCGImage(at: requestedTime, actualTime: &actualTime)
    } catch {
        fail("AVAssetImageGenerator failed at event \(eventIndex), \(timestamp)s: \(error)")
    }

    let ciImage = CIImage(cgImage: cgImage)
    guard let srgbImage = context.createCGImage(ciImage, from: ciImage.extent, format: .RGBA8, colorSpace: sRGB) else {
        fail("failed to create sRGB image for event \(eventIndex)")
    }

    let outputPath = outputURL.appendingPathComponent(String(format: "event_%04d.png", eventIndex))
    writeImage(srgbImage, outputPath, .png)

    let actualSeconds = CMTimeGetSeconds(actualTime)
    manifest += "\(eventIndex),\(String(format: "%.6f", timestamp)),\(String(format: "%.6f", actualSeconds)),\(outputPath.path)\n"
    print("\(eventIndex),\(String(format: "%.6f", timestamp)),\(outputPath.path)")
    renderedCount += 1
}

try manifest.write(to: manifestURL, atomically: true, encoding: .utf8)
print("rendered_count=\(renderedCount)")
print("manifest=\(manifestURL.path)")
