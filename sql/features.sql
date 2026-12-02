SELECT
    p.split,
    p.label,
    COALESCE(du.d, 0) AS deg_u,
    COALESCE(dv.d, 0) AS deg_v,
    (SELECT COUNT(*) FROM edges WHERE src = p.u AND dst = p.v) AS is_edge,
    (SELECT COUNT(*)
       FROM edges a JOIN edges b ON a.dst = b.dst
      WHERE a.src = p.u AND b.src = p.v) AS common_nbrs
FROM pairs p
LEFT JOIN deg du ON du.node = p.u
LEFT JOIN deg dv ON dv.node = p.v;
