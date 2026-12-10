import Foundation
import PDFKit
import AppKit

// Usage: herbid_pdf_page <pdf_path> <1-based-page> <out_jpg_path> [max_width]
let args = CommandLine.arguments
guard args.count >= 4,
      let pageNum = Int(args[2]),
      let doc = PDFDocument(url: URL(fileURLWithPath: args[1])),
      pageNum >= 1, pageNum <= doc.pageCount,
      let page = doc.page(at: pageNum - 1) else {
    fputs("ERR: invalid pdf or page\n", stderr)
    exit(1)
}

let maxW = args.count >= 5 ? (CGFloat(Double(args[4]) ?? 1200.0)) : 1200.0
let bounds = page.bounds(for: .mediaBox)
let scale = min(2.2, maxW / max(1.0, bounds.width))
let rw = max(1, Int((bounds.width * scale).rounded()))
let rh = max(1, Int((bounds.height * scale).rounded()))

let img = page.thumbnail(of: CGSize(width: rw, height: rh), for: .mediaBox)
guard let tiff = img.tiffRepresentation,
      let srcRep = NSBitmapImageRep(data: tiff),
      let cg = srcRep.cgImage else {
    fputs("ERR: render failed\n", stderr)
    exit(2)
}

let rep = NSBitmapImageRep(
    bitmapDataPlanes: nil, pixelsWide: cg.width, pixelsHigh: cg.height,
    bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
    colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0
)!
NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
NSGraphicsContext.current?.imageInterpolation = .high
NSColor.white.setFill()
NSRect(x: 0, y: 0, width: cg.width, height: cg.height).fill()
NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
    .draw(in: NSRect(x: 0, y: 0, width: cg.width, height: cg.height))
NSGraphicsContext.restoreGraphicsState()

guard let jpg = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.85]) else {
    fputs("ERR: jpeg encode failed\n", stderr)
    exit(3)
}
try jpg.write(to: URL(fileURLWithPath: args[3]))
print("OK \(doc.pageCount)")
