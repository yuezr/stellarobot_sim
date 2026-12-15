from pathlib import Path
import trimesh
import numpy as np

mesh_dir = Path("src/stella_reorientation/assets/robots/gaiahand20_right/meshes")

# 预简化比例 - 更激进地圆滑原始网格
PRE_SIMPLIFY_RATIO = 0.15
# 凸包简化比例
HULL_RATIO = 0.35
# 最小面数
MIN_FACES = 20

for src in sorted(mesh_dir.glob("*.STL")):
    mesh = trimesh.load(src, force="mesh", process=False)

    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))

    # 策略：激进预简化 + 多次平滑 + 保守凸包简化
    # 目标：在生成凸包前就把关节圆滑掉
    
    # 第一步：激进简化原始网格，只保留 15% 的面
    try:
        pre_target = max(30, int(len(mesh.faces) * PRE_SIMPLIFY_RATIO))
        mesh_pre = mesh.simplify_quadric_decimation(face_count=pre_target)
        if mesh_pre is None or len(mesh_pre.faces) == 0:
            mesh_pre = mesh
    except:
        mesh_pre = mesh
    
    # 第二步：对简化后的网格进行多次迭代平滑
    # 使用 Laplacian 平滑去除尖锐特征
    try:
        # trimesh 的 smooth_laplacian 方法（如果存在）
        # 备选：手动平滑 - 将每个顶点向其邻居的平均位置移动
        vertices = mesh_pre.vertices.copy()
        for _ in range(3):  # 3次迭代平滑
            new_vertices = vertices.copy()
            for i, neighbors in enumerate(mesh_pre.vertex_neighbors):
                if len(neighbors) > 0:
                    neighbor_positions = vertices[neighbors]
                    # 移动到邻居平均位置的 50%
                    new_vertices[i] = 0.5 * vertices[i] + 0.5 * neighbor_positions.mean(axis=0)
            vertices = new_vertices
        
        mesh_smooth = mesh_pre.copy()
        mesh_smooth.vertices = vertices
        mesh_smooth.fix_normals()
    except Exception as e:
        print(f"  Warning: smoothing failed for {src.name}: {e}")
        mesh_smooth = mesh_pre
    
    # 第三步：在平滑后的网格上计算凸包
    hull = mesh_smooth.convex_hull
    
    # 第四步：保守简化凸包
    if len(hull.faces) > 0:
        target = max(MIN_FACES, int(len(hull.faces) * HULL_RATIO))
        
        try:
            hull_simplified = hull.simplify_quadric_decimation(face_count=target)
            
            if hull_simplified is None or len(hull_simplified.faces) == 0:
                hull_simplified = hull
                print(f"  Warning: hull simplification failed for {src.name}")
        except Exception as e:
            print(f"  Warning: hull simplification error for {src.name}: {e}")
            hull_simplified = hull
    else:
        hull_simplified = hull
    
    # 导出
    out = mesh_dir / f"{src.stem}_collision_cvx.obj"
    hull_simplified.export(out)

    print(
        f"{src.name} -> {out.name}: "
        f"{len(mesh.vertices)}v/{len(mesh.faces)}f -> "
        f"{len(mesh_pre.vertices)}v/{len(mesh_pre.faces)}f (pre) -> "
        f"{len(mesh_smooth.vertices)}v/{len(mesh_smooth.faces)}f (smooth) -> "
        f"{len(hull.vertices)}v/{len(hull.faces)}f (hull) -> "
        f"{len(hull_simplified.vertices)}v/{len(hull_simplified.faces)}f"
    )
