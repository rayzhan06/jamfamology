// 用 macOS 內建的 Vision 去背：cutout 輸出資料夾 照片1 照片2 ...
import Foundation
import Vision
import CoreImage
let a = CommandLine.arguments
let out = URL(fileURLWithPath: a[1])
let ctx = CIContext()
for p in a.dropFirst(2) {
  autoreleasepool {
    let u = URL(fileURLWithPath: p)
    let name = u.deletingPathExtension().lastPathComponent
    do {
      let h = VNImageRequestHandler(url: u)
      let r = VNGenerateForegroundInstanceMaskRequest()
      try h.perform([r])
      guard let o = r.results?.first else { print("FAIL \(name) 找不到主體"); return }
      let b = try o.generateMaskedImage(ofInstances: o.allInstances, from: h, croppedToInstancesExtent: false)
      try ctx.writePNGRepresentation(of: CIImage(cvPixelBuffer: b), to: out.appendingPathComponent(name + ".png"), format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)
      print("OK \(name) \(o.allInstances.count)")
    } catch { print("FAIL \(name) \(error.localizedDescription)") }
  }
}
