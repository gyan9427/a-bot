import React from 'react';

interface TranscriptProps {
  text: string;
  isPartial?: boolean;
  confidence?: number;
  title?: string;
}

export const Transcript: React.FC<TranscriptProps> = ({ 
  text, 
  isPartial = false, 
  confidence = 0,
  title = "Transcript"
}) => {
  const displayText = text.trim() || (isPartial ? "Listening..." : "No speech detected");
  const isEmpty = !text.trim();

  return (
    <div className="transcript-section">
      <h3 className="transcript-title">
        {title}
        {confidence > 0 && (
          <span style={{ 
            fontSize: '0.8rem', 
            fontWeight: 'normal', 
            color: '#6b7280',
            marginLeft: '10px'
          }}>
            ({confidence.toFixed(1)}% confidence)
          </span>
        )}
        {isPartial && (
          <span style={{ 
            fontSize: '0.8rem', 
            fontWeight: 'normal', 
            color: '#667eea',
            marginLeft: '10px'
          }}>
            (partial)
          </span>
        )}
      </h3>
      <div className={`transcript-content ${isEmpty ? 'empty' : ''}`}>
        {displayText}
      </div>
    </div>
  );
};

