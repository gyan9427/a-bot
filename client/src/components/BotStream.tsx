import React from 'react';
import { Bot } from 'lucide-react';

interface BotStreamProps {
  text: string;
  isPartial?: boolean;
  isGenerating?: boolean;
}

export const BotStream: React.FC<BotStreamProps> = ({ 
  text, 
  isPartial = false, 
  isGenerating = false 
}) => {
  const displayText = text.trim() || (isGenerating ? "JUNO is thinking..." : "Waiting for your message...");
  const isEmpty = !text.trim() && !isGenerating;

  return (
    <div className="bot-response">
      <h3 className="bot-response-title">
        <div className="bot-avatar">J</div>
        JUNO
        {isPartial && (
          <span style={{ 
            fontSize: '0.8rem', 
            fontWeight: 'normal', 
            color: '#667eea',
            marginLeft: '10px'
          }}>
            (streaming)
          </span>
        )}
        {isGenerating && !text.trim() && (
          <span style={{ 
            fontSize: '0.8rem', 
            fontWeight: 'normal', 
            color: '#6b7280',
            marginLeft: '10px'
          }}>
            (thinking)
          </span>
        )}
      </h3>
      <div className={`bot-response-content ${isEmpty ? 'empty' : ''}`}>
        {displayText}
        {isPartial && text.trim() && (
          <span className="cursor-blink">|</span>
        )}
      </div>
    </div>
  );
};

