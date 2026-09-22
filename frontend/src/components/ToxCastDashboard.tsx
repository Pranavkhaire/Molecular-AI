import React, { useState, useMemo } from 'react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell, ReferenceLine, CartesianGrid } from 'recharts';
import styles from './ToxCastDashboard.module.css';
import { Download, Search } from 'lucide-react';

interface ToxCastDashboardProps {
  data: Array<{ Assay: string, Probability: number }>;
}

export const ToxCastDashboard: React.FC<ToxCastDashboardProps> = ({ data }) => {
  const [searchTerm, setSearchTerm] = useState('');
  const [filterCat, setFilterCat] = useState<'All' | 'High' | 'Moderate' | 'Low'>('All');
  
  const metrics = useMemo(() => {
    let high = 0, mod = 0, low = 0;
    data.forEach(d => {
      if (d.Probability >= 0.8) high++;
      else if (d.Probability >= 0.5) mod++;
      else low++;
    });
    return { high, mod, low };
  }, [data]);

  const histogramData = useMemo(() => {
    const bins = Array(20).fill(0).map((_, i) => ({ range: `${(i*0.05).toFixed(2)}-${((i+1)*0.05).toFixed(2)}`, count: 0, min: i*0.05, max: (i+1)*0.05 }));
    data.forEach(d => {
      let binIdx = Math.floor(d.Probability / 0.05);
      if (binIdx >= 20) binIdx = 19;
      bins[binIdx].count++;
    });
    return bins;
  }, [data]);

  const sortedData = useMemo(() => {
    return [...data].sort((a, b) => b.Probability - a.Probability);
  }, [data]);

  const filteredData = useMemo(() => {
    return sortedData.filter(d => {
      const matchSearch = d.Assay.toLowerCase().includes(searchTerm.toLowerCase());
      let matchCat = true;
      if (filterCat === 'High') matchCat = d.Probability >= 0.8;
      else if (filterCat === 'Moderate') matchCat = d.Probability >= 0.5 && d.Probability < 0.8;
      else if (filterCat === 'Low') matchCat = d.Probability < 0.5;
      
      return matchSearch && matchCat;
    });
  }, [sortedData, searchTerm, filterCat]);

  const top10 = sortedData.slice(0, 10);

  const getCat = (p: number) => p >= 0.8 ? 'High' : p >= 0.5 ? 'Moderate' : 'Low';
  const getCatColor = (p: number) => p >= 0.8 ? '#ef4444' : p >= 0.5 ? '#f59e0b' : '#3b82f6';

  const downloadCsv = () => {
    const headers = ['Assay Name', 'Probability', 'Category'];
    const rows = sortedData.map(d => `"${d.Assay}",${d.Probability.toFixed(4)},${getCat(d.Probability)}`);
    const csvContent = [headers.join(','), ...rows].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', 'toxcast_predictions.csv');
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className={styles.container}>
      <div className={styles.header}>
        <h3>Predicted ToxCast Assay Activity</h3>
        <p className={styles.disclaimer}>
          The model predicts activity across individual ToxCast-related assays. These predictions should not be interpreted as a universal measure of human toxicity.
        </p>
      </div>

      <div className={styles.summaryGrid}>
        <div className={`${styles.summaryCard} ${styles.cardHigh}`}>
          <div className={styles.scCount}>{metrics.high}</div>
          <div className={styles.scLabel}>High Activity Assays (p ≥ 0.8)</div>
        </div>
        <div className={`${styles.summaryCard} ${styles.cardMod}`}>
          <div className={styles.scCount}>{metrics.mod}</div>
          <div className={styles.scLabel}>Moderate Activity Assays (0.5 ≤ p &lt; 0.8)</div>
        </div>
        <div className={`${styles.summaryCard} ${styles.cardLow}`}>
          <div className={styles.scCount}>{metrics.low}</div>
          <div className={styles.scLabel}>Low Activity Assays (p &lt; 0.5)</div>
        </div>
      </div>

      <div className={styles.section}>
        <h4>Distribution of Predicted Assay Activity</h4>
        <div className={styles.chartWrapper}>
          <ResponsiveContainer width="100%" height={250}>
            <BarChart data={histogramData} margin={{ top: 20, right: 30, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" vertical={false} />
              <XAxis dataKey="range" stroke="#94a3b8" fontSize={10} angle={-45} textAnchor="end" height={50} />
              <YAxis stroke="#94a3b8" fontSize={12} />
              <Tooltip 
                contentStyle={{ backgroundColor: '#141a26', border: '1px solid #3c4b64', borderRadius: '8px' }}
                cursor={{ fill: 'rgba(255,255,255,0.05)' }}
              />
              <ReferenceLine x="0.45-0.50" stroke="#f59e0b" strokeDasharray="3 3" label={{ value: 'Moderate', position: 'top', fill: '#f59e0b' }} />
              <ReferenceLine x="0.75-0.80" stroke="#ef4444" strokeDasharray="3 3" label={{ value: 'High', position: 'top', fill: '#ef4444' }} />
              <Bar dataKey="count" name="Assays" fill="#3b82f6" radius={[4, 4, 0, 0]}>
                {histogramData.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={entry.max > 0.8 ? '#ef4444' : entry.max > 0.5 ? '#f59e0b' : '#3b82f6'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className={styles.section}>
        <h4>Top 10 Predicted Assays</h4>
        <div className={styles.tableWrapper}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th>Assay Name</th>
                <th style={{ width: '120px' }}>Category</th>
                <th style={{ width: '200px' }}>Probability</th>
              </tr>
            </thead>
            <tbody>
              {top10.map((d, i) => (
                <tr key={i}>
                  <td className={styles.assayName}>{d.Assay}</td>
                  <td>
                    <span className={`${styles.badge} ${styles['badge'+getCat(d.Probability)]}`}>
                      {getCat(d.Probability)}
                    </span>
                  </td>
                  <td>
                    <div className={styles.probBarContainer}>
                      <span className={styles.probText}>{d.Probability.toFixed(4)}</span>
                      <div className={styles.probTrack}>
                        <div 
                          className={styles.probFill} 
                          style={{ width: `${d.Probability * 100}%`, backgroundColor: getCatColor(d.Probability) }}
                        />
                      </div>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className={styles.section}>
        <div className={styles.tableHeader}>
          <h4>All 617 Assay Predictions</h4>
          <button className={styles.downloadBtn} onClick={downloadCsv}>
            <Download size={16} /> Download CSV
          </button>
        </div>
        
        <div className={styles.filters}>
          <div className={styles.searchBox}>
            <Search size={16} color="#94a3b8" />
            <input 
              type="text" 
              placeholder="Search assays (e.g. GPCR)..." 
              value={searchTerm}
              onChange={e => setSearchTerm(e.target.value)}
            />
          </div>
          <div className={styles.catFilter}>
            <select value={filterCat} onChange={e => setFilterCat(e.target.value as any)}>
              <option value="All">All Categories</option>
              <option value="High">High Activity (≥0.8)</option>
              <option value="Moderate">Moderate Activity (0.5-0.8)</option>
              <option value="Low">Low Activity (&lt;0.5)</option>
            </select>
          </div>
        </div>

        <div className={styles.fullTableWrapper}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th>Assay Name</th>
                <th style={{ width: '120px' }}>Category</th>
                <th style={{ width: '120px', textAlign: 'right' }}>Probability</th>
              </tr>
            </thead>
            <tbody>
              {filteredData.map((d, i) => (
                <tr key={i}>
                  <td className={styles.assayName}>{d.Assay}</td>
                  <td>
                    <span className={`${styles.badge} ${styles['badge'+getCat(d.Probability)]}`}>
                      {getCat(d.Probability)}
                    </span>
                  </td>
                  <td style={{ textAlign: 'right', fontWeight: 600 }}>{d.Probability.toFixed(4)}</td>
                </tr>
              ))}
              {filteredData.length === 0 && (
                <tr>
                  <td colSpan={3} style={{ textAlign: 'center', padding: '2rem', color: '#94a3b8' }}>
                    No assays match your filters.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
